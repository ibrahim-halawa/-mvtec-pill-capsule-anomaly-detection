"""Classical training-free reference: phase-only transform scores for both categories."""
import sys
sys.path.insert(0, '.')
import harness
for cat in ('capsule', 'pill'):
    harness.cmd_pot(cat)
