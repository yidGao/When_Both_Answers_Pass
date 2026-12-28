"""Run after r7_rebuild.py and r8_rebuild.py. No model downloads or GPU required."""
import r9_analyze, r9_budget, r9_routes, r9_tables, r9_ablation
if __name__=='__main__':
    r9_budget.main()
    r9_analyze.analyze()
    r9_routes.main()
    r9_ablation.main()
    r9_tables.main()
    print('Regenerated intervention, passage substitutions, calibration runs and manuscript tables.')
