"""Recreate every round 11 result, including the inputs to the LaTeX tables."""
from r11_analyze import analysis
from r11_application import run
from r11_paper import main
from r11_check import check
if __name__=='__main__':
    analysis()
    check()
    run()
    main()
    print('Round 11 replay succeeded.')
