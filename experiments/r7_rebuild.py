"""Rebuild the aggregate tables and embedded figure using only the archived scores and NumPy."""
from r7_analysis import behavior,MS
from r7_crossfit import run
import r7_device,r7_gap,r7_patch_analysis,r6_analysis,r6_transfer_analysis,r6_checks
from pathlib import Path
import runpy
def main():
    assert Path('results').is_dir() and Path('tables/generated').is_dir()
    r6_analysis.render()
    r6_analysis.patch()
    r6_analysis.patch(True)
    r6_transfer_analysis.main()
    r6_checks.layout_checks()
    r6_checks.replay()
    r6_checks.by_gold()
    for stage in ['render6','panel7','natural7']:
        behavior(MS,stage)
        run(stage,MS)
    r7_gap.main()
    r7_patch_analysis.run()
    r7_device.main()
    runpy.run_path('r7_figure.py')
    print('Rebuilt the round 6 and 7 tables and tables/generated/layout_points.tex')
if __name__=='__main__':main()
