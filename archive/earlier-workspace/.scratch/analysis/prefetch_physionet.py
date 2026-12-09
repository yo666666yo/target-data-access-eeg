import time
from moabb.datasets import PhysionetMI
from moabb.paradigms import MotorImagery
ds = PhysionetMI(); par = MotorImagery()
ok, bad = [], []
for s in ds.subject_list:
    for attempt in range(3):
        try:
            X, y, _ = par.get_data(dataset=ds, subjects=[s])
            ok.append(s); print(f"subj={s} X={X.shape}", flush=True); break
        except Exception as e:
            if attempt == 2:
                bad.append(s); print(f"subj={s} FAILED {type(e).__name__}", flush=True)
            else:
                time.sleep(3)
print(f"[done] ok={len(ok)} failed={bad}", flush=True)
