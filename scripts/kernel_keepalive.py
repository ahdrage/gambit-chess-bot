# Runs inside the Colab kernel (colab exec -f) so the runtime counts as busy and is not reclaimed as idle while
# the local machine sleeps. The first VM survived the local machine going offline only because a kernel job was
# running; the second VM, with only ssh-launched jobs, was reclaimed ~10 min after the last client request.
# Prints a short heartbeat every 10 minutes for up to 23 hours; exits early when /content/STOP_KEEPALIVE exists,
# so the runtime can go idle and be reclaimed once all results are copied off.
import os
import subprocess
import time

t0 = time.time()
while time.time() - t0 < 23 * 3600 and not os.path.exists("/content/STOP_KEEPALIVE"):
    out = subprocess.run("tail -c 300 $(ls -t /content/joblogs/*.log 2>/dev/null | head -1) 2>/dev/null | tail -1; tail -1 /content/logs/prepare.log 2>/dev/null",
                         shell=True, capture_output=True, text=True).stdout.strip().replace("\n", " | ")
    print(time.strftime("%H:%M:%S"), out[-200:], flush=True)
    for _ in range(60):
        if os.path.exists("/content/STOP_KEEPALIVE"):
            break
        time.sleep(10)
