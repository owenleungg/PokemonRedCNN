# run a trained model in game using pyboy
# loads a checkpoint, captures the screen and ram each frame, runs inference
# and sends the predicted action to the emulator

import argparse
from pathlib import Path

import torch
from pyboy import PyBoy
from torchvision import transforms

from emulator_utils import load_state_from_path, resolve_state_path
from model import PokemonRedCNN
from ram_utils import read_ram_vector

# action space: label (model output) -> pyboy window event
from pyboy.utils import WindowEvent

LABEL_TO_PRESS = {
    0: WindowEvent.PRESS_ARROW_UP,
    1: WindowEvent.PRESS_ARROW_DOWN,
    2: WindowEvent.PRESS_ARROW_LEFT,
    3: WindowEvent.PRESS_ARROW_RIGHT,
    4: WindowEvent.PRESS_BUTTON_A,
    5: WindowEvent.PRESS_BUTTON_B,
    6: WindowEvent.PRESS_BUTTON_START,
    7: WindowEvent.PRESS_BUTTON_SELECT,
}

LABEL_TO_RELEASE = {
    0: WindowEvent.RELEASE_ARROW_UP,
    1: WindowEvent.RELEASE_ARROW_DOWN,
    2: WindowEvent.RELEASE_ARROW_LEFT,
    3: WindowEvent.RELEASE_ARROW_RIGHT,
    4: WindowEvent.RELEASE_BUTTON_A,
    5: WindowEvent.RELEASE_BUTTON_B,
    6: WindowEvent.RELEASE_BUTTON_START,
    7: WindowEvent.RELEASE_BUTTON_SELECT,
}

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = _PROJECT_ROOT / "checkpoints"
ROM_PATH = _PROJECT_ROOT / "pokemon_red.gb"
ACTION_FREQ = 4


def load_model(checkpoint_path: Path, device="cpu"):
    net = PokemonRedCNN()
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    net.load_state_dict(state)
    net.eval()
    return net


def capture_frame(pyboy):
    # capture current screen as grayscale image (160x144)
    screen = pyboy.screen.image.copy()
    return screen.convert("L")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Checkpoint name (e.g. model_PokemonRedCNN_bs64_lr0.01_epoch29)",
    )
    parser.add_argument(
        "--state",
        type=str,
        default=None,
        metavar="NAME",
        help="PyBoy .state file: relative names resolve under save_states/; absolute paths are used as-is.",
    )
    args = parser.parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = CHECKPOINTS_DIR / ckpt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_model(ckpt, device)
    transform = transforms.Compose([transforms.ToTensor()])

    pyboy = PyBoy(
        str(ROM_PATH),
        no_input=False,
        window="SDL2",
        sound_emulated=False,
    )
    if args.state is not None:
        state_path = resolve_state_path(args.state)
        if not state_path.is_file():
            raise FileNotFoundError(f"State file not found: {state_path}")
        load_state_from_path(pyboy, state_path)
        print(f"Loaded emulator state from {state_path}", flush=True)

    game_frame = 0
    print("Running AI. Close the PyBoy window to exit.")

    try:
        while True:
            if not pyboy.tick():
                break
            game_frame += 1

            if game_frame % ACTION_FREQ == 0:
                # capture screen and RAM, preprocess, and infer
                img = capture_frame(pyboy)
                ram = read_ram_vector(pyboy)
                x = transform(img).unsqueeze(0).to(device)
                ram_t = torch.tensor(ram, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits = net(x, ram_t)
                action = int(logits.argmax(dim=1).item())

                pyboy.send_input(LABEL_TO_PRESS[action])
                for _ in range(ACTION_FREQ - 1):
                    if not pyboy.tick():
                        break
                    game_frame += 1
                pyboy.send_input(LABEL_TO_RELEASE[action])
    finally:
        pyboy.stop()

    print("Evaluation ended.")


if __name__ == "__main__":
    main()
