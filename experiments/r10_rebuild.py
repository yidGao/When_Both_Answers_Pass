"""Read scores saved on disk. No GPU or model libraries needed."""
import r10_analyze,r10_transfer,r10_check,r10_plot,r10_paper
if __name__=='__main__':
    for k in ('route10','frame10'):r10_analyze.analyze(prefix=k)
    r10_transfer.run()
    r10_check.run()
    r10_plot.main()
    r10_paper.main()
    print('Rebuilt round 10 tables and figure.')
