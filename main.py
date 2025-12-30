import time
from capture import capture_frame


def run_once():
    frame = capture_frame()



if __name__ == "__main__":
    try:
        while True:
            run_once()
            time.sleep(0.2)  # Run every 1 second
    except KeyboardInterrupt:
        print("Stop by user.")

        