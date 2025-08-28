import json
import torch
import numpy as np
import tqdm
from transformers import WhisperProcessor
from transformers.generation.logits_process import SuppressTokensLogitsProcessor
import onnxruntime as ort
import soundfile as sf
from typing import Optional, Tuple, List, Dict
from pydantic import BaseModel, Field
import ffmpeg
from transformers import AutoConfig
import mimetypes
from pathlib import Path
from transformers import GenerationConfig
from transformers.generation.logits_process import WhisperTimeStampLogitsProcessor, SuppressTokensAtBeginLogitsProcessor, LogitsProcessorList
from transformers.models.whisper.generation_whisper import _pad_to_max_length
from transformers.generation.stopping_criteria import StoppingCriteriaList, EosTokenCriteria, MaxLengthCriteria
from torch import nn


class WhisperONNXPipeline:
    def __init__(self, model_dir: str, language: Optional[str] = None):
        self.language = language

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = True
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        if ort.get_device() == "GPU":
            self.providers = [
                ("CUDAExecutionProvider", {
                    "device_id": 0,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "EXHAUSTIVE",
                    "do_copy_in_default_stream": True,
                    "enable_skip_layer_norm_strict_mode": True,
                    "use_tf32": True,
                })
            ]
        else:
            self.providers = ["CPUExecutionProvider"]

        self.encoder_session = ort.InferenceSession(f"{model_dir}/encoder_model.onnx", sess_options=so,
                                                    providers=self.providers)
        self.decoder_session = ort.InferenceSession(f"{model_dir}/decoder_model.onnx", sess_options=so,
                                                    providers=self.providers)
        self.decoder_with_past_session = ort.InferenceSession(f"{model_dir}/decoder_with_past_model.onnx",
                                                              sess_options=so, providers=self.providers)

        self.processor = WhisperProcessor.from_pretrained(model_dir)
        self.config = AutoConfig.from_pretrained(f'{model_dir}')
        self.generation_config = GenerationConfig(**json.load(open(f"{model_dir}/generation_config.json")))
        self.generation_config.num_beams = 1

        if hasattr(self.generation_config, "no_timestamps_token_id"):
            self.timestamp_begin = self.generation_config.no_timestamps_token_id + 1
        else:
            # BC for models missing the `no_timestamps_token_id` in the generation config when generating short-form with no timestamps
            # We set the timestamp begin token larger than the vocab size, such that the timestamp condition is never met in the decoding loop
            self.timestamp_begin = self.config.vocab_size + 1

        forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=self.language, task="transcribe")
        begin_index = len(forced_decoder_ids)

        logits_processors = self._retrieve_logit_processors(self.generation_config, None, begin_index, 'cpu')
        self.logits_processor = LogitsProcessorList()
        self.stopping_criteria = StoppingCriteriaList()

        for item in logits_processors:
            self.logits_processor.append(item)

        criteria = StoppingCriteriaList()
        if self.generation_config.max_length is not None:
            max_position_embeddings = getattr(self.config, "max_position_embeddings", None)
            criteria.append(
                MaxLengthCriteria(
                    max_length=self.generation_config.max_length,
                    max_position_embeddings=max_position_embeddings,
                )
            )
        if self.generation_config.eos_token_id is not None:
            criteria.append(EosTokenCriteria(eos_token_id=self.generation_config.eos_token_id))
        for item in criteria:
            self.stopping_criteria.append(item)

        # default variable for whisper-large-v3 on generation step
        self.input_stride = 2
        self.time_precision = 0.02

    @staticmethod
    def _flatten_beam_dim(tensor: torch.Tensor) -> torch.Tensor:
        """[batch_size, num_beams, ...] -> [batch_size * num_beams, ...]"""
        shape = list(tensor.shape)
        return torch.reshape(tensor, [shape[0] * shape[1]] + shape[2:])

    @staticmethod
    def _unflatten_beam_dim(tensor: torch.Tensor, batch_size: int, num_beams: int) -> torch.Tensor:
        """[batch_size * num_beams, ...] -> [batch_size, num_beams, ...]"""
        shape = list(tensor.shape)
        return torch.reshape(tensor, [batch_size, num_beams] + shape[1:])

    @staticmethod
    def _gather_beams(tensor: torch.Tensor, beam_indices: torch.Tensor) -> torch.Tensor:
        """
        Gathers the beam slices indexed by beam_indices into new beam array.

        Args:
            tensor (`torch.Tensor`): A tensor containing data to be gathered. The tensor is a 2D or a 3D tensor
                with the two first dimensions depicting the batch and the beam dimensions.
            beam_indices (`torch.Tensor` of shape `(batch_size, num_beams_to_select)`): The indices of the beams to
                select .

        Returns:
            A tensor with the selected beams
        """
        # `take_along_dim` requires its indices arg to have the same number of dims as `input`
        while len(beam_indices.shape) < len(tensor.shape):
            beam_indices = beam_indices.unsqueeze(-1)
        gathered_tensor = torch.take_along_dim(input=tensor, indices=beam_indices, dim=1)
        return gathered_tensor

    @staticmethod
    def _retrieve_logit_processors(generation_config, logits_processor, begin_index, device):
        generation_config.return_timestamps = True
        if generation_config.return_timestamps is True:
            timestamp_processor = WhisperTimeStampLogitsProcessor(generation_config, begin_index=begin_index)
            logits_processor = (
                [timestamp_processor] if logits_processor is None else [timestamp_processor] + logits_processor
            )

        if generation_config.suppress_tokens is not None:
            suppress_tokens_processor = SuppressTokensLogitsProcessor(generation_config.suppress_tokens,
                                                                      device=device)
            logits_processor = (
                [suppress_tokens_processor]
                if logits_processor is None
                else [suppress_tokens_processor] + logits_processor
            )
            generation_config.suppress_tokens = None

        if generation_config.begin_suppress_tokens is not None:
            begin_suppress_processor = SuppressTokensAtBeginLogitsProcessor(
                generation_config.begin_suppress_tokens, begin_index=begin_index, device=device
            )
            logits_processor = (
                [begin_suppress_processor]
                if logits_processor is None
                else [begin_suppress_processor] + logits_processor
            )
            generation_config.begin_suppress_tokens = None
        return logits_processor

    @staticmethod
    def _convert_to_wav(self, file: Path, output_directory: Path, sampling_rate) -> Path:
        output_file = output_directory.joinpath(f"{file.stem}.wav")
        (
            ffmpeg
            .input(file)
            .output(output_file,
                    acodec='pcm_s16le',
                    ar=sampling_rate,
                    ac=1
                    )
            .overwrite_output()
            .run()
        )
        return output_file

    def _extract_features(self, file: str) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        file = Path(file)
        mime_type, _ = mimetypes.guess_type(file)
        container_type, extension = mime_type.split("/")
        if container_type.startswith("audio"):
            sample_rate = sf.info(file).samplerate
            if sample_rate != self.processor.feature_extractor.sampling_rate:
                file = self._convert_to_wav(file, file.parent, self.processor.feature_extractor.sampling_rate)
        elif container_type.startswith("video"):
            file = self._convert_to_wav(file, file.parent, self.processor.feature_extractor.sampling_rate)
        else:
            raise Exception(f"Passed unsupported file with mimetype: '{mime_type}'.")

        waveform, sample_rate = sf.read(file, dtype="float32")

        if sample_rate != self.processor.feature_extractor.sampling_rate:
            raise Exception(f"Found difference between sampling rates. Actual: {sample_rate} Hz, "
                            f"expected: {self.processor.feature_extractor.sampling_rate} Hz.")

        input_features = self.processor.feature_extractor(
            raw_speech=waveform, sampling_rate=self.processor.feature_extractor.sampling_rate, truncation=False,
            padding="longest", return_tensors="pt"
        ).input_features
        forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=self.language, task="transcribe")
        return input_features, forced_decoder_ids

    def _retrieve_segment(self, seek_sequence, seek_outputs, time_offset, seek_num_frames,
            time_precision_features, prev_idx, idx, return_token_timestamps, decoder_input_ids
    ):
        # find the predicted "end of segment" predictions of Whisper
        # "end of segment" predictions occur whenever Whisper predicts a timestamp token
        timestamp_tokens: torch.Tensor = seek_sequence.ge(self.timestamp_begin)
        single_timestamp_ending = timestamp_tokens[-2:].tolist() == [False, True]
        timestamp_segment_indices = torch.where(timestamp_tokens[:-1] & timestamp_tokens[1:])[0]
        timestamp_segment_indices.add_(1)
        token_timestamps = seek_outputs[idx]["token_timestamps"] if return_token_timestamps else []
        idx_offset = decoder_input_ids.shape[-1]
        device = seek_sequence.device

        # If whisper predicted a "end of segment" via a timestep token, let's go ever each
        # "end of segment" prediction and slice the decoding into segments accordingly
        if len(timestamp_segment_indices) > 0:
            # if the output contains two consecutive timestamp tokens
            slices = timestamp_segment_indices.tolist()
            segments = []
            if single_timestamp_ending:
                slices.append(len(seek_sequence))
            else:
                # we want to include the last timestamp token in the last segment to know it was no single ending
                slices[-1] += 1

            last_slice = 0
            # Add each segment to list of all segments
            for i, current_slice in enumerate(slices):
                is_last_slice = i == len(slices) - 1
                sliced_tokens = seek_sequence[last_slice:current_slice]
                start_timestamp_pos = sliced_tokens[0] - self.timestamp_begin
                idx_sliced_tokens = -1 if not is_last_slice or single_timestamp_ending else -2
                end_timestamp_pos = sliced_tokens[idx_sliced_tokens] - self.timestamp_begin
                segments.append(
                    {
                        "start": time_offset[prev_idx]
                                 + start_timestamp_pos.to(torch.float32 if device.type == "mps" else torch.float64)
                                 * self.time_precision,
                        "end": time_offset[prev_idx]
                               + end_timestamp_pos.to(torch.float32 if device.type == "mps" else torch.float64)
                               * self.time_precision,
                        "tokens": sliced_tokens,
                        "idxs": (idx_offset + last_slice, idx_offset + current_slice),
                        "result": seek_outputs[idx],
                    }
                )
                if return_token_timestamps:
                    segments[-1]["token_timestamps"] = (
                            token_timestamps[idx_offset + last_slice: idx_offset + current_slice] + time_offset[
                        prev_idx]
                    )
                last_slice = current_slice

            if single_timestamp_ending:
                # single timestamp at the end means no speech after the last timestamp.
                segment_offset = seek_num_frames[prev_idx]
            else:
                # otherwise, ignore the unfinished segment and seek to the last timestamp
                # here we throw away all predictions after the last predicted "end of segment"
                # since we are cutting right in the middle of an audio
                last_timestamp_pos = seek_sequence[last_slice - 2].item() - self.timestamp_begin
                segment_offset = last_timestamp_pos * self.input_stride
        else:
            # If whisper does not predict any "end of segment" token, then
            # the whole decoding is considered a segment and we add it to the list of segments
            timestamps = seek_sequence[timestamp_tokens.nonzero().flatten()]
            last_timestamp_pos = int(seek_num_frames[prev_idx] * time_precision_features / self.time_precision)
            if timestamps.numel() > 0 and timestamps[-1] != self.timestamp_begin:
                # no consecutive timestamps but it has a timestamp; use the last one.
                last_timestamp_pos = (timestamps[-1] - self.timestamp_begin).to(
                    torch.float32 if device.type == "mps" else torch.float64
                )
            segments = [
                {
                    "start": time_offset[prev_idx],
                    "end": time_offset[prev_idx] + last_timestamp_pos * self.time_precision,
                    "tokens": seek_sequence,
                    "idxs": (idx_offset, idx_offset + len(seek_sequence)),
                    "result": seek_outputs[idx],
                }
            ]
            if return_token_timestamps:
                segments[-1]["token_timestamps"] = (
                        token_timestamps[idx_offset: idx_offset + len(seek_sequence)] + time_offset[prev_idx]
                )
            segment_offset = seek_num_frames[prev_idx]

        return segments, int(segment_offset)

    def __call__(self, file: str, return_timestamps: bool = False, return_language: bool = False) -> Dict:
        input_features, forced_decoder_ids = self._extract_features(file)

        max_frames: int = input_features.shape[-1]
        seek = torch.tensor([0])

        current_segments = [[]]
        cur_bsz = 1
        seek_sequence_list = [None for _ in range(cur_bsz)]
        seek_outputs_list = [None for _ in range(cur_bsz)]
        needs_fallback = [False for _ in range(cur_bsz)]
        should_skip = [False for _ in range(cur_bsz)]
        fallback_index_map = list(range(cur_bsz))

        pb = tqdm.tqdm(total=max_frames)

        while seek < max_frames:
            time_offset = (
                    seek.to(torch.float64) * self.time_precision / self.input_stride
            )
            seek_num_frames = (max_frames - seek).clamp(max=self.processor.feature_extractor.nb_max_frames)

            # cut out a segment from the entire spectrogram
            segment = input_features[..., seek:seek + seek_num_frames]
            if segment.shape[-1] < self.processor.feature_extractor.nb_max_frames:
                pad_size = self.processor.feature_extractor.nb_max_frames - segment.shape[-1]
                segment = torch.nn.functional.pad(segment, (0, pad_size))

            # get encoder representation
            encoder_outputs = self.encoder_session.run(
                output_names=[output.name for output in self.encoder_session.get_outputs()],
                input_feed={"input_features": segment.cpu().numpy()}
            )[0]

            seek_outputs = self._generate(
                encoder_outputs=encoder_outputs,
                forced_decoder_ids=forced_decoder_ids
            )
            batch_idx_map = [0]
            seek_sequences, seek_outputs = seek_outputs[:, 3:], seek_outputs

            for i, seek_sequence in enumerate(seek_sequences):
                # remove all padding tokens, except for the eos token
                if seek_sequence[-1] == self.generation_config.pad_token_id:
                    num_paddings = (seek_sequence == self.generation_config.pad_token_id).sum()
                    if self.generation_config.pad_token_id == self.generation_config.eos_token_id:
                        # we do not remove the eos token id since it is needed for avg logprob calculation in _need_fallback
                        num_paddings -= 1
                    if num_paddings != 0:
                        seek_sequence = seek_sequence[:-num_paddings]

                needs_fallback[i], should_skip[i] = False, False

                if seek_sequence[-1] == self.generation_config.eos_token_id:
                    seek_sequence = seek_sequence[:-1]

                seek_sequence_list[fallback_index_map[i]] = seek_sequence
                seek_outputs_list[fallback_index_map[i]] = seek_outputs[i]

            if len(fallback_index_map) == 0 or 0 == len([None]) - 1:
                seek_sequences = seek_sequence_list
                seek_outputs = seek_outputs_list

            for i, seek_sequence in enumerate(seek_sequences):
                prev_i = batch_idx_map[i]

                if should_skip[i]:
                    seek[prev_i] += seek_num_frames[prev_i]
                    continue

                segments, segment_offset = self._retrieve_segment(
                    seek_sequence=seek_sequence,
                    seek_outputs=seek_outputs,
                    time_offset=time_offset,
                    seek_num_frames=seek_num_frames,
                    time_precision_features=0.01,
                    prev_idx=prev_i,
                    idx=i,
                    return_token_timestamps=None,
                    decoder_input_ids=torch.tensor([50258, 50263, 50360]),
                )

                seek[prev_i] += segment_offset

                current_segments[prev_i] += segments
            pb.update(segment_offset)

        padded_outputs = _pad_to_max_length(
            current_segments=current_segments,
            pad_token_id=self.generation_config.pad_token_id,
            device='cpu',
            padding_side="right",
            return_token_timestamps=None,
            force_unique_generate_call=False,
        )

        text, optional = self.processor.tokenizer._decode_asr(
            [{"tokens": padded_outputs}],
            return_timestamps=return_timestamps,
            return_language=return_language,
            time_precision=0.02,
        )

        return text, optional

    def _get_running_beams_for_next_iteration(
        self,
        topk_log_probs: torch.Tensor,
        topk_running_sequences: torch.Tensor,
        topk_running_beam_indices: torch.Tensor,
        next_token_hits_stopping_criteria: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Given the top-K continuations, their scores, and whether they hit a stopping criteria, select the
        best non-finished beams to continue beam search in the next iteration.
        """
        # To prevent these just finished sequences from being used in subsequent iterations, set their log probs
        # to a very large negative value
        topk_running_log_probs = topk_log_probs + next_token_hits_stopping_criteria.to(torch.float32) * -1.0e9

        next_topk_indices = torch.topk(topk_running_log_probs, k=self.generation_config.num_beams)[1]
        running_sequences = self._gather_beams(topk_running_sequences, next_topk_indices)
        running_beam_scores = self._gather_beams(topk_running_log_probs, next_topk_indices)
        running_beam_indices = self._gather_beams(topk_running_beam_indices, next_topk_indices)
        return running_sequences, running_beam_scores, running_beam_indices

    def _update_finished_beams(
        self,
        sequences: torch.Tensor,
        topk_running_sequences: torch.Tensor,
        beam_scores: torch.Tensor,
        topk_log_probs: torch.Tensor,
        beam_indices: torch.Tensor,
        topk_running_beam_indices: torch.Tensor,
        is_sent_finished: torch.Tensor,
        next_token_hits_stopping_criteria: torch.Tensor,
        top_num_beam_mask: torch.Tensor,
        cur_len: int,
        decoder_prompt_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Updates the finished beams if (and only if) there are new completed sequences that have a higher score than
        the current finished sequences.
        """
        # Only the top `num_beam` sequences can be considered for the final returned sequences. Remember: the
        # remaining sequences only exist as a backup to ensure that we have at least `num_beams` sequences to
        # continue.
        did_top_num_beams_just_finished = next_token_hits_stopping_criteria & top_num_beam_mask[None, :]

        # Further process topk logits for the finished beams
        # - add length penalty
        topk_log_probs = topk_log_probs / ((cur_len + 1 - decoder_prompt_len) ** self.generation_config.length_penalty)
        # - make sure no scores can be added anymore if beam is full and early stopping is on
        beams_in_batch_are_full = torch.all(is_sent_finished, axis=-1, keepdims=True) & (self.generation_config.early_stopping is True)
        topk_log_probs += beams_in_batch_are_full.to(torch.float32) * -1.0e9
        # - make sure still running sequences cannot be chosen as finalized beam
        topk_log_probs += (~did_top_num_beams_just_finished) * -1.0e9

        # Get finalized  `num_beam` sequences for the next generation step -- combine the previous finalized
        # data with the new finalized sequences (if any, non-finalized sequences have a very large negative score
        # in this step), and keep the best `num_beams` sequences.
        merged_sequences = torch.cat((sequences, topk_running_sequences), dim=1)
        merged_scores = torch.cat((beam_scores, topk_log_probs), dim=1)
        merged_beam_indices = torch.cat((beam_indices, topk_running_beam_indices), dim=1)
        merged_is_sent_finished = torch.cat((is_sent_finished, did_top_num_beams_just_finished), dim=1)
        topk_merged_indices = torch.topk(merged_scores, k=self.generation_config.num_beams)[1]
        sequences = self._gather_beams(merged_sequences, topk_merged_indices)
        beam_scores = self._gather_beams(merged_scores, topk_merged_indices)
        beam_indices = self._gather_beams(merged_beam_indices, topk_merged_indices)
        is_sent_finished = self._gather_beams(merged_is_sent_finished, topk_merged_indices)
        return sequences, beam_scores, beam_indices, is_sent_finished

    def _beam_search_has_unfinished_sequences(
            self,
            running_beam_scores: torch.Tensor,
            beam_scores: torch.Tensor,
            is_sent_finished: torch.Tensor,
            next_token_hits_stopping_criteria: torch.Tensor,
            cur_len: int,
            decoder_prompt_len: int
    ):
        """
        Beam Search stopping condition -- halts the generation loop if any of these conditions becomes False
        """
        # a. Can the open beams improve the top completed scores?
        # early_stopping == False -> apply heuristic = always get the best score from
        #   `cur_len - decoder_prompt_len`. See the discussion below for more details.
        #   https://github.com/huggingface/transformers/pull/20901#issuecomment-1369845565
        # early_stopping == "never" -> compute the best score from `max_length` or `cur_len`, depending on the
        #   sign of `length_penalty`. Positive `length_penalty` favors longer sequences, thus we use
        #   `max_length` there.
        if self.generation_config.early_stopping == "never" and self.generation_config.length_penalty > 0.0:
            best_hypothetical_length = self.generation_config.max_length - decoder_prompt_len
        else:
            best_hypothetical_length = cur_len - decoder_prompt_len
        best_possible_running_score = running_beam_scores[:, :1] / (best_hypothetical_length ** self.generation_config.length_penalty)
        worst_finished_score = torch.where(is_sent_finished, torch.min(beam_scores, dim=1, keepdim=True)[0], -1.0e9)
        improvement_possible = torch.any(best_possible_running_score > worst_finished_score)

        # b. Is there still a beam without fully completed sequences? This is only relevant if early_stopping is
        # enabled, where we want to finish as soon as all beams have a completed sequence.
        exists_open_beam = ~(torch.all(is_sent_finished) & (self.generation_config.early_stopping is True))

        # c. Have we hit a stopping criteria with all running sequences and have no way to continue? e.g. we have
        # reached `max_length``
        valid_continuations = ~torch.all(next_token_hits_stopping_criteria)

        return improvement_possible & exists_open_beam & valid_continuations

    def _generate(
            self,
            encoder_outputs: np.ndarray,
            forced_decoder_ids: list
    ) -> np.ndarray:
        n_eos_tokens = 1
        beams_to_keep = max(2, 1 + n_eos_tokens) * self.generation_config.num_beams
        top_num_beam_mask = torch.cat(
            (torch.ones((self.generation_config.num_beams), dtype=torch.bool), torch.zeros((beams_to_keep - self.generation_config.num_beams), dtype=torch.bool)),
            dim=0,
        ).to('cpu')


        tokens = [self.config.decoder_start_token_id] + [tid for _, tid in forced_decoder_ids[:-1]]
        decoder_input_tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).repeat_interleave(
            self.generation_config.num_beams, dim=0)

        batch_size_unflattened, cur_len = decoder_input_tokens.shape[:2]
        batch_size = batch_size_unflattened // self.generation_config.num_beams

        decoder_prompt_len = cur_len
        this_peer_finished = False

        running_sequences = torch.full(
            (batch_size, self.generation_config.num_beams, self.generation_config.max_length),
            fill_value=self.config.eos_token_id,
            dtype=torch.int64,
            device=decoder_input_tokens.device,
        )
        running_sequences[:, :, :cur_len] = self._unflatten_beam_dim(decoder_input_tokens, batch_size, self.generation_config.num_beams)
        sequences = running_sequences.detach().clone()

        # per batch, beam-item score, logprobs
        # initialise score of first beam with 0 and the rest with -1e9. This makes sure that only tokens
        # of the first beam are considered to avoid sampling the exact same tokens across all beams.
        running_beam_scores = torch.zeros((batch_size, self.generation_config.num_beams), dtype=torch.float, device=decoder_input_tokens.device)
        running_beam_scores[:, 1:] = -1e9
        beam_scores = torch.full((batch_size, self.generation_config.num_beams), fill_value=-1e9, dtype=torch.float, device=decoder_input_tokens.device)

        # per batch, beam-item state bit indicating if sentence has finished.
        is_sent_finished = torch.zeros((batch_size, self.generation_config.num_beams), dtype=torch.bool, device=decoder_input_tokens.device)

        # per batch, beam-item state bit indicating if there are valid continuations.
        next_token_hits_stopping_criteria = torch.zeros(
            (batch_size, self.generation_config.num_beams), dtype=torch.bool, device=decoder_input_tokens.device
        )

        # per batch selected beam indices
        running_beam_indices = torch.full(
            (batch_size, self.generation_config.num_beams, self.generation_config.max_length - cur_len), fill_value=-1, dtype=torch.int32, device=decoder_input_tokens.device
        )
        beam_indices = running_beam_indices.detach().clone()

        iteration = 0

        last_hidden_state = torch.from_numpy(encoder_outputs).repeat_interleave(self.generation_config.num_beams, dim=0)
        model_inputs = {"encoder_hidden_states": last_hidden_state.cpu().numpy()}
        while not this_peer_finished:
            flat_running_sequences = self._flatten_beam_dim(running_sequences[:, :, :cur_len])

            outputs = self._run_decoder(flat_running_sequences if not iteration else flat_running_sequences[:, -1:], model_inputs, iteration)
            logits = torch.from_numpy(outputs[0])
            logits = logits[:, -1, :].to(copy=True, dtype=torch.float32, device=decoder_input_tokens.device)
            log_probs = nn.functional.log_softmax(logits, dim=-1)
            log_probs = self.logits_processor(flat_running_sequences, log_probs)

            log_probs = self._unflatten_beam_dim(log_probs, batch_size, self.generation_config.num_beams)
            log_probs = log_probs + running_beam_scores[:, :, None]
            log_probs = torch.reshape(log_probs, (batch_size, self.generation_config.num_beams * self.config.vocab_size))

            topk_log_probs, topk_running_sequences, topk_running_beam_indices = self._get_top_k_continuations(
                accumulated_log_probs=log_probs,
                running_sequences=running_sequences,
                running_beam_indices=running_beam_indices,
                cur_len=cur_len,
                decoder_prompt_len=decoder_prompt_len,
                do_sample=False,
                beams_to_keep=beams_to_keep,
                batch_size=batch_size,
            )

            # d. Check which running sequences have finished
            next_token_hits_stopping_criteria = self.stopping_criteria(
                self._flatten_beam_dim(topk_running_sequences[:, :, : cur_len + 1]),  # remove unfilled token indexes
                None,
            )
            next_token_hits_stopping_criteria = self._unflatten_beam_dim(
                next_token_hits_stopping_criteria, batch_size, beams_to_keep
            )

            # e. Get the non-finished running `num_beams` sequences for the next generation step
            running_sequences, running_beam_scores, running_beam_indices = self._get_running_beams_for_next_iteration(
                topk_log_probs=topk_log_probs,
                topk_running_sequences=topk_running_sequences,
                topk_running_beam_indices=topk_running_beam_indices,
                next_token_hits_stopping_criteria=next_token_hits_stopping_criteria
            )

            # f. Update the completed beams if a new high score in a finished sequence is found
            sequences, beam_scores, beam_indices, is_sent_finished = self._update_finished_beams(
                sequences=sequences,
                topk_running_sequences=topk_running_sequences,
                beam_scores=beam_scores,
                topk_log_probs=topk_log_probs,
                beam_indices=beam_indices,
                topk_running_beam_indices=topk_running_beam_indices,
                is_sent_finished=is_sent_finished,
                next_token_hits_stopping_criteria=next_token_hits_stopping_criteria,
                top_num_beam_mask=top_num_beam_mask,
                cur_len=cur_len,
                decoder_prompt_len=decoder_prompt_len
            )

            layers = self.config.decoder_layers
            if not iteration:
                for i in range(layers):
                    base = 1 + i * 4
                    model_inputs.update({
                        f"past_key_values.{i}.decoder.key": outputs[base],
                        f"past_key_values.{i}.decoder.value": outputs[base + 1],
                        f"past_key_values.{i}.encoder.key": outputs[base + 2],
                        f"past_key_values.{i}.encoder.value": outputs[base + 3],
                    })
                model_inputs.pop("encoder_hidden_states")
            else:
                for i in range(layers):
                    base = 1 + i * 2
                    model_inputs.update({
                        f"past_key_values.{i}.decoder.key": outputs[base],
                        f"past_key_values.{i}.decoder.value": outputs[base + 1],
                    })

            cur_len = cur_len + 1
            this_peer_finished = not self._beam_search_has_unfinished_sequences(
                running_beam_scores,
                beam_scores,
                is_sent_finished,
                next_token_hits_stopping_criteria,
                cur_len,
                decoder_prompt_len
            )
            iteration += 1
            torch.cuda.empty_cache()
        sequences = self._flatten_beam_dim(sequences[:, : self.generation_config.num_return_sequences, :])
        beam_scores = self._flatten_beam_dim(beam_scores[:, : self.generation_config.num_return_sequences])
        beam_indices = self._flatten_beam_dim(beam_indices[:, : self.generation_config.num_return_sequences, :])

        # Crop the static-shaped tensors to the actual size.
        # `beam_indices` is initialized with -1s, and is updated with the beam index of the generated token at each
        # step. We can use it to detect the generated length, which may be != `cur_len`  (e.g. selected beam is from a
        # previous decoding iteration)
        max_generated_length = ((beam_indices + 1).bool()).sum(dim=1).max()
        output_length = decoder_prompt_len + max_generated_length
        sequences = sequences[:, :output_length]
        beam_indices = beam_indices[:, :max_generated_length]

        return sequences

    def _run_decoder(self, decoder_input_ids, model_inputs, iteration):
        model_inputs["input_ids"] = decoder_input_ids.cpu().numpy()

        session = self.decoder_session if not iteration else self.decoder_with_past_session
        return session.run(
            output_names=[output.name for output in session.get_outputs()],
            input_feed=model_inputs
        )

    def _get_top_k_continuations(
        self,
        accumulated_log_probs: torch.Tensor,
        running_sequences: torch.Tensor,
        running_beam_indices: torch.Tensor,
        cur_len: int,
        decoder_prompt_len: int,
        do_sample: bool,
        beams_to_keep: int,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get top-K continuations given the accumulated log probs on the next token.

        A few notes to understand what's going on:
        1. Each item in batch has `num_beams` * `vocab_size` candidate continuations. For each item, get the
        top K [K = (number of EOS tokens + 1) * `num_beams`] candidates with the highest accumulated
        log-probabilities, or sample them without replacement using the accumulated scores
        2. We gather the top K (as opposed to `num_beams`, or any number lower than K) here so that we have at
        least `num_beams` sequences remaining to continue the live beam search.
        3. Note that other stopping criteria might result in impossible to continue beams, i.e. all continuations
        selected in this step hit the stopping criteria.
        """
        # TODO (joao): This function should take an optional beam scorer function, to manipulate the scores after
        # token selection. The function should be an argument exposed, so that custom scoring functions can be
        # defined.

        # Gather the top K scores from _all_ beams.
        if do_sample:
            topk_indices = torch.multinomial(
                nn.functional.softmax(accumulated_log_probs, dim=-1), num_samples=beams_to_keep
            )
            topk_log_probs = torch.gather(input=accumulated_log_probs, dim=1, index=topk_indices)
        else:
            topk_log_probs, topk_indices = torch.topk(accumulated_log_probs, k=beams_to_keep)

        # Gather K top beams, recover the beam index by floor division and token id by modulo division
        topk_current_beam_indices = topk_indices // self.config.vocab_size
        topk_running_beam_indices = self._gather_beams(running_beam_indices, topk_current_beam_indices)
        topk_running_sequences = self._gather_beams(running_sequences, topk_current_beam_indices)
        topk_ids = topk_indices % self.config.vocab_size

        # Update sequences for the K top-k new sequences.
        topk_running_sequences[:, :, cur_len] = topk_ids

        # we want to store the beam indices with batch information -> real beam index = beam index % num beams
        batch_offset = torch.arange(batch_size, device=topk_ids.device).view(-1, 1) * self.generation_config.num_beams
        batch_modified_indices = topk_current_beam_indices + batch_offset
        topk_running_beam_indices[:, :, cur_len - decoder_prompt_len] = batch_modified_indices

        return topk_log_probs, topk_running_sequences, topk_running_beam_indices


if __name__ == "__main__":
    pipeline = WhisperONNXPipeline(
        model_dir="export/models/whisper-large-v3",
        # model_dir="onnx_gpu_whisper-large-v3",
        # model_dir="export/models/whisper-large-v2",
        # model_dir="export/models/whisper-tiny",
        language="ru"
    )

    audio_path = r"E:\Projects\Transcription\results\video_2024-11-29_17-49-53.wav"
    text, optional = pipeline(audio_path)

    print("Text:", text)