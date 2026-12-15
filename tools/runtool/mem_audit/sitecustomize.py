"""Child-process entry for the runtool memory audit: imported by Python's
site machinery when the runner places this directory on PYTHONPATH with
AITK_MEM_AUDIT=1. No effect on any process launched without both."""
import os

if os.environ.get("AITK_MEM_AUDIT") == "1":
    try:
        import mem_audit_probe
        mem_audit_probe.activate()
    except Exception as e:  # a failed audit must never kill the job
        print(f"[mem-audit] activation failed: {e}", flush=True)
