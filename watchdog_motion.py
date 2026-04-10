import os
import time
import json
import subprocess

CONFIG_PATH = "/home/raspberrypi/security_cam/config.json"
HEARTBEAT_PATH = "/home/raspberrypi/security_cam/logs/heartbeat.txt"
STATE_PATH = "/home/raspberrypi/security_cam/logs/watchdog_state.json"
SERVICE_NAME = "motion.service"
HEARTBEAT_MAX_AGE = 120

def load_config():
    with open(CONFIG_PATH, "r") as fh:
        cfg = json.load(fh)
    return cfg["telegram_token"], cfg["telegram_chat_id"]

def send_telegram_message(token, chat_id, text):
    subprocess.run([
        "curl", "-s",
        "-F", f"chat_id={chat_id}",
        "-F", f"text={text}",
        f"https://api.telegram.org/bot{token}/sendMessage"
    ], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def service_is_active():
    result = subprocess.run(
        ["systemctl", "is-active", SERVICE_NAME],
        capture_output=True,
        text=True
    )
    return result.stdout.strip() == "active"

def heartbeat_ok():
    if not os.path.exists(HEARTBEAT_PATH):
        return False
    try:
        with open(HEARTBEAT_PATH, "r") as fh:
            ts = int(fh.read().strip())
        return (time.time() - ts) <= HEARTBEAT_MAX_AGE
    except Exception:
        return False

def load_state():
    if not os.path.exists(STATE_PATH):
        return {"last_problem": ""}
    try:
        with open(STATE_PATH, "r") as fh:
            return json.load(fh)
    except Exception:
        return {"last_problem": ""}

def save_state(state):
    with open(STATE_PATH, "w") as fh:
        json.dump(state, fh)

def main():
    token, chat_id = load_config()
    state = load_state()

    if not service_is_active():
        problem_text = "System prestal fungovat. Dovod: motion.service nie je active."
    elif not heartbeat_ok():
        problem_text = "System prestal fungovat. Dovod: hlavna aplikacia neposiela heartbeat."
    else:
        problem_text = ""

    last_problem = state.get("last_problem", "")

    if problem_text:
        if problem_text != last_problem:
            send_telegram_message(token, chat_id, problem_text)
            state["last_problem"] = problem_text
    else:
        if last_problem:
            send_telegram_message(token, chat_id, "System je znova v poriadku.")
            state["last_problem"] = ""

    save_state(state)

if __name__ == "__main__":
    main()
