"""Runs inside the Colab kernel (keeps the session active). Executes jobs from /content/queue.txt in order.

Each line: <job-name> <shell command>. Finished jobs are appended to /content/queue.done with their exit code.
Lines can be appended while it runs; it exits when the file contains a line 'STOP' and nothing is left.
"""
import os
import subprocess
import time

Q, DONE = "/content/queue.txt", "/content/queue.done"


def done_names():
    if not os.path.exists(DONE):
        return set()
    return {l.split()[0] for l in open(DONE) if l.strip()}


while True:
    lines = [l.strip() for l in open(Q)] if os.path.exists(Q) else []
    finished = done_names()
    todo = [l for l in lines if l and not l.startswith("#") and l != "STOP" and l.split()[0] not in finished]
    if not todo:
        if "STOP" in lines:
            print("QUEUE_EMPTY_STOP", flush=True)
            break
        time.sleep(60)
        continue
    name, cmd = todo[0].split(" ", 1)
    print(f"START {name} {time.strftime('%H:%M:%S')}", flush=True)
    os.makedirs("/content/joblogs", exist_ok=True)
    with open(f"/content/joblogs/{name}.log", "a") as lf:
        rc = subprocess.call(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, cwd="/content")
    with open(DONE, "a") as f:
        f.write(f"{name} {rc} {time.strftime('%H:%M:%S')}\n")
    print(f"END {name} rc={rc} {time.strftime('%H:%M:%S')}", flush=True)
