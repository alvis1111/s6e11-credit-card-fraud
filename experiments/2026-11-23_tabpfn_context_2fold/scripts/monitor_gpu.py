"""Sample GPU power/temp/clocks every 0.5 s and flush each row, so a hard power cut leaves the last moments on disk."""
import csv, subprocess, sys, time

out = sys.argv[1]
Q = "power.draw,temperature.gpu,utilization.memory,memory.used,utilization.gpu,clocks.sm,clocks.mem"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["t_s"] + Q.split(",") + ["iso"])
    t0 = time.time()
    while True:
        r = subprocess.run(["nvidia-smi", "--query-gpu=" + Q, "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        row = [x.strip() for x in r.stdout.strip().split(",")] if r.stdout else []
        w.writerow([f"{time.time()-t0:.2f}"] + row + [time.strftime("%H:%M:%S")])
        f.flush()
        time.sleep(0.5)
