"""Entry point.

Usage:
    python main.py train        # train the AI model
    python main.py monitor      # console monitoring (60 readings)
    python main.py dashboard    # web dashboard at http://127.0.0.1:5000
"""
import sys


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "train":
        import model
        model.train()
    elif cmd == "monitor":
        import monitor
        monitor.run()
    elif cmd == "dashboard":
        import app
        app.app.run(port=5000)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
