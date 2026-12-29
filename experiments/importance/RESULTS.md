# Results, read by the rules of DESIGN.md

2026-12-28, 17:50 to 22:51. 44 trainings (4 pilot runs, 40 evaluated), no failure, nothing left out. Numbers: `summary.out`, `results.json`; change of the violation 1 - Sat
in percent, paired over seeds 0 to 4, with 95 % t interval. All final values were computed a second time by listing every walk (`verify_final.out`: no difference above 1e-15).

## A. Batches of equal cost, constant learning rate, four premises
One batch +14.7 [+3.1, +26.2], moving average +16.6 [-2.5, +35.7] against exact training (paper: +15.4 +- 10.5 and +17.9 +- 20.4).
Walks on which all premises are above 0.5, and share of them with the conclusion above 0.5: exact 911 and 95.9 %; one batch 1,930 and 81.7 %; moving average 1,150 and 75.9 %.
Difference of the share: 14.2 [6.1, 22.3] and 20.0 [13.3, 26.7] points; also at the thresholds 0.3 and 0.7 and without a threshold (thresholds.json).
Answer: the higher truth value of the clause under exact training comes with active premises.

## B. Importance sampling, constant learning rate (pilot chose B = 1,024, renewal every 10 steps)
Four premises -7.4 [-28.9, +14.1]: keeps up -> recommended because its step costs a tenth. It leaves fewer active walks: 240 against 911, difference -671 [-927, -415].
Two premises +15.7 [+6.9, +24.5]: exact training stays recommended against importance sampling (the moving average with 65,536 walks keeps up there).

## C. Learning rate falling to zero, four premises
Against exact training with the same schedule: moving average 1,048,576 +19.7 [+7.2, +32.3]; moving average 65,536 +10.0 [-10.1, +30.2]; importance sampling -19.3 [-38.2, -0.5].
A uniform batch (65,536) keeps up within the resolution -> the recommendation "exact" is limited to the constant learning rate as far as smaller uniform batches are concerned.
The interval of importance sampling excludes zero only just (on the log scale it includes zero, -0.23 [-0.48, +0.02]); four of five seeds are lower by 12 to 42 %, one by 0.7 %.

## D. Reduced state (Proposition 15), one ternary Form S atom, chi = 4
Training graph, p = 2: 66 instead of 256 values, gradient 6.4 s and 4.3 GB (full state 12.6 GB). First million edges: p = 2 2.1 s and 1.6 GB (full state 3.2 s, 4.7 GB); p = 3 6.7 s and 4.6 GB.
p = 1: slower than the full state (2.8 s instead of 1.9 s). Error against enumeration in float64 below 5e-9 (value) and 7e-7 (gradient, relative).
