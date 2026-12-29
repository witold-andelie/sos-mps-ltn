# Design, fixed before the first run

Written on 2026-12-28, last changed at 17:46, before any of these runs. Results are reported whatever they are.
(For this repository, one sentence on folders and one on the order of the work were left out here; nothing else was changed.)

## What has been settled without training (stored networks, activation.py)
Four premises, equal time: exact training has 911 walks on which all premises are called suspicious (true labels: 980) and the conclusion holds on 96 % of them;
labels alone 151 walks and 35 %; the two stored networks of B = 1,024 have 0 such walks. The networks of the batches of equal cost were never saved.

## Common to all runs
AML training graph, p = 6, clause with four premises (K = 5, 55,587,346 walks) unless stated otherwise, two label sentences, Sat = mean of the three truth values,
network, labels, initial parameters, Adam and seeds 0 to 4 of the earlier studies. Time budget T of a seed: training time of its 5,000 exact steps (long_clause.py,
equal_time.py), evaluations not counted. As in labels_first.py the time is counted in steps, because other programs on the computer can disturb the clock:
an arm gets 5,000 times (milliseconds of an exact step) / (milliseconds of its own step) steps, both measured in one session by `final_runs.py cost`. Exact values by sums without subtraction (window_sums.py). Every network is saved at T.
Reported at T: 1 - Sat, the three truth values, walks with all premises above 0.5 (active walks), share of them with the conclusion above 0.5.
Comparisons are paired by seed, change of 1 - Sat in percent with 95 % t interval, as in the paper.

## A. Batches of equal cost, networks saved (gap: activity of the premises)
B = 1,048,576, one batch and moving average (weight 0.01), constant learning rate 0.01. 10 runs.
Question: is the higher truth value of the clause under exact training accompanied by active premises, compared with batches of the same cost?

## B. Importance sampling (gap: missing baseline)
Half of the batch uniform, half drawn in proportion to the violation Y of an earlier network, by a backward pass through the recursion; weights 1 / (1/2 + N q / 2);
the proposal is renewed every m steps; the root is taken of the weighted batch mean. Constant learning rate 0.01.
Pilot with seed 100, which is not used later, full time T: (B, m) = (1,024, 10), (1,024, 100), (16,384, 10), (16,384, 100).
The pair with the lowest 1 - Sat at T is used for seeds 0 to 4, for four premises and for two premises (K = 3, 27,440,166 walks, T about 253 s).
Rule: interval below zero -> importance sampling is better than exact training and is recommended; interval contains zero -> it keeps up, recommended because it is
the cheaper step; interval above zero -> exact training stays recommended for this case.

## C. Falling learning rate (gap: one learning rate only)
The learning rate falls linearly with the steps from 0.01 to 0 at T. This is a harder test for exact training than a constant 0.003, because it removes most of
the noise of the batches at the end and leaves the speed at the beginning.
Arms: exact; moving average with B = 1,048,576; moving average with B = 65,536; importance sampling with the pair chosen in B. 20 runs.
Rule: if a uniform batch keeps up with exact training here, the recommendation "exact" is limited to the constant learning rate.

## D. Reduced state (gap: practical limit for relations), no training
Form S atom, chi = 4, q = 2, state C(10 + p, p): value, gradient, time, memory on the training graph (p = 1, 2) and on the first million edges (p = 1, 2, 3), against
enumeration in float64.

Not done, and stated as limits: a new data set, other weights of the sentences, clauses that were not selected, mining of the worst walks.
