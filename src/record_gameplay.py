"""
Controls:
  - D-Pad: Arrow keys 
  - A button: A key
  - B button: S key
  - Start: Enter key
  - Select: Backspace

Record toggle: R key 
Close the pyboy window to stop recording and exit
"""

import argparse
import csv
import queue
from pathlib import Path

from PIL import Image
from pynput import keyboard
from pyboy import PyBoy
from pyboy.utils import WindowEvent

from emulator_utils import load_state_from_path, resolve_state_path
from ram_utils import read_ram_vector, RAM_DIM

# maps action names to integer labels
ACTION_SPACE = {
    "up": 0,
    "down": 1,
    "left": 2,
    "right": 3,
    "a": 4,
    "b": 5,
    "start": 6,
    "select": 7,
}

# maps pyboy window event to action name
WINDOW_EVENT_TO_ACTION = {
    WindowEvent.PRESS_ARROW_UP: "up",
    WindowEvent.PRESS_ARROW_DOWN: "down",
    WindowEvent.PRESS_ARROW_LEFT: "left",
    WindowEvent.PRESS_ARROW_RIGHT: "right",
    WindowEvent.PRESS_BUTTON_A: "a",
    WindowEvent.PRESS_BUTTON_B: "b",
    WindowEvent.PRESS_BUTTON_START: "start",
    WindowEvent.PRESS_BUTTON_SELECT: "select",
}

WINDOW_EVENT_TO_RELEASE = {
    WindowEvent.PRESS_ARROW_UP: WindowEvent.RELEASE_ARROW_UP,
    WindowEvent.PRESS_ARROW_DOWN: WindowEvent.RELEASE_ARROW_DOWN,
    WindowEvent.PRESS_ARROW_LEFT: WindowEvent.RELEASE_ARROW_LEFT,
    WindowEvent.PRESS_ARROW_RIGHT: WindowEvent.RELEASE_ARROW_RIGHT,
    WindowEvent.PRESS_BUTTON_A: WindowEvent.RELEASE_BUTTON_A,
    WindowEvent.PRESS_BUTTON_B: WindowEvent.RELEASE_BUTTON_B,
    WindowEvent.PRESS_BUTTON_START: WindowEvent.RELEASE_BUTTON_START,
    WindowEvent.PRESS_BUTTON_SELECT: WindowEvent.RELEASE_BUTTON_SELECT,
}

# maps pynput keyboard keys to pyboy window events
KEY_TO_WINDOW_EVENT = {
    keyboard.Key.up: WindowEvent.PRESS_ARROW_UP,
    keyboard.Key.down: WindowEvent.PRESS_ARROW_DOWN,
    keyboard.Key.left: WindowEvent.PRESS_ARROW_LEFT,
    keyboard.Key.right: WindowEvent.PRESS_ARROW_RIGHT,
    keyboard.KeyCode.from_char("a"): WindowEvent.PRESS_BUTTON_A,
    keyboard.KeyCode.from_char("A"): WindowEvent.PRESS_BUTTON_A,
    keyboard.KeyCode.from_char("s"): WindowEvent.PRESS_BUTTON_B,
    keyboard.KeyCode.from_char("S"): WindowEvent.PRESS_BUTTON_B,
    keyboard.Key.enter: WindowEvent.PRESS_BUTTON_START,
    keyboard.Key.backspace: WindowEvent.PRESS_BUTTON_SELECT,
}

# paths and constants
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROM_PATH = _PROJECT_ROOT / "pokemon_red.gb"

# shared queue for key presses from the pynput listener: (WindowEvent, label) tuples
key_press_queue: queue.Queue = queue.Queue()

recording_enabled: list = [False]

# toggle recording on/off
RECORD_TOGGLE_KEYS = {keyboard.KeyCode.from_char("r"), keyboard.KeyCode.from_char("R")}

# callback for pynput keyboard listener: on valid key press, pushes (WindowEvent, label) to the queue
def on_key_press(key):
    if key in RECORD_TOGGLE_KEYS:
        recording_enabled[0] = not recording_enabled[0]
        status = "ON" if recording_enabled[0] else "OFF"
        print(f"Recording {status}", flush=True)
        return
    event = KEY_TO_WINDOW_EVENT.get(key)
    if event is not None:
        action = WINDOW_EVENT_TO_ACTION.get(event)
        if action is not None:
            label = ACTION_SPACE[action]
            key_press_queue.put((event, label))

# create dataset directory structure and initialize labels.csv
def setup_dataset(dataset_dir: Path):
    images_dir = dataset_dir / "images"
    labels_csv = dataset_dir / "labels.csv"
    images_dir.mkdir(parents=True, exist_ok=True)
    write_header = not labels_csv.exists()
    csv_file = open(labels_csv, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    if write_header:
        ram_cols = [f"ram_{i}" for i in range(RAM_DIM)]
        writer.writerow(["filename", "label"] + ram_cols)
    return csv_file, writer, images_dir

# generate unique frame filenames
def get_next_frame_name(images_dir: Path):
    existing = list(images_dir.glob("frame_*.png"))
    if not existing:
        return "frame_0001.png"
    numbers = [int(p.stem.split("_")[1]) for p in existing]
    next_num = max(numbers) + 1
    return f"frame_{next_num:04d}.png"


def capture_and_save_frame(pyboy, images_dir):
    # grab the current screen from pyboy, process it, and save to images directory
    screen_image = pyboy.screen.image.copy()
    # convert to grayscale
    gray = screen_image.convert("L")
    filename = get_next_frame_name(images_dir)
    filepath = images_dir / filename
    gray.save(filepath)
    return filename


def main():
    parser = argparse.ArgumentParser(
        description="Record labeled gameplay for Pokemon Red (toggle recording with R).",
    )
    parser.add_argument(
        "--state",
        type=str,
        default=None,
        metavar="NAME",
        help="PyBoy .state file: relative names resolve under save_states/; absolute paths are used as-is.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset",
        choices=["dataset", "hidden_dataset"],
        help="Project-root folder for images/ and labels.csv (default: dataset; use hidden_dataset for holdout data).",
    )
    args = parser.parse_args()

    dataset_dir = _PROJECT_ROOT / args.dataset
    print("Recording OFF", flush=True)
    csv_file, csv_writer, images_dir = setup_dataset(dataset_dir)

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

    # start keyboard listener
    listener = keyboard.Listener(on_press=on_key_press)
    listener.start()

    try:
        while True:
            # tick() advances emulation by one frame and processes input
            if not pyboy.tick():
                break

            if recording_enabled[0]:
                while True:
                    try:
                        _, label = key_press_queue.get_nowait()
                    except queue.Empty:
                        break
                    filename = capture_and_save_frame(pyboy, images_dir)
                    ram = read_ram_vector(pyboy)
                    row = [filename, label] + ram.tolist()
                    csv_writer.writerow(row)
                    csv_file.flush()
            else:
                while True:
                    try:
                        key_press_queue.get_nowait()
                    except queue.Empty:
                        break
    finally:
        listener.stop()
        csv_file.close()
        pyboy.stop()

    print(f"Recording complete. Dataset saved to {dataset_dir}")


if __name__ == "__main__":
    main()
