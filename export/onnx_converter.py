from argparse import ArgumentParser, Namespace
from optimum.exporters.onnx import main_export
from optimum.exporters.onnx.model_configs import WhisperOnnxConfig
from torch.jit import TracerWarning
from transformers import AutoConfig
import warnings
import os


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument("--model_id", type=str, default="openai/whisper-large-v3", help="")
    parser.add_argument("--output_folder", type=str, default="models", help="")
    parser.add_argument("--device", type=str, default="cuda:0", help="")
    parser.add_argument("--slim", default=True, action="store_true", help="")
    parser.add_argument("--do_validation", default=False, action="store_true", help="")
    return parser.parse_args()


if __name__ == "__main__":
    warnings.filterwarnings('ignore', category=TracerWarning)
    args = parse_args()
    config = AutoConfig.from_pretrained(args.model_id)

    custom_whisper_onnx_config = WhisperOnnxConfig(
        config=config,
        task="automatic-speech-recognition",
    )

    decoder_with_past_config = custom_whisper_onnx_config.with_behavior("decoder", use_past=True,
                                                                        use_past_in_inputs=True)

    custom_onnx_configs = {
        "decoder_with_past_model": decoder_with_past_config,
    }

    main_export(
        args.model_id,
        output=os.path.join(args.output_folder, args.model_id.split("/")[-1]),
        no_post_process=True,
        custom_onnx_configs=custom_onnx_configs,
        device="cuda:0",
        slim=args.slim,
        do_validation=args.do_validation,
    )