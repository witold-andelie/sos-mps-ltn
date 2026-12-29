## importance sampling against batches of equal cost, four premises
constant, against one batch (new runs): violation, % -19.2026 [-35.0319, -3.3733]; A_rule +0.0220 [-0.0112, +0.0552]; A_pos +0.0088 [-0.0372, +0.0547]; A_neg +0.0499 [+0.0344, +0.0653]
constant, against moving average (new runs): violation, % -20.7609 [-30.2133, -11.3085]; A_rule +0.0143 [-0.0205, +0.0491]; A_pos +0.0222 [-0.0016, +0.0460]; A_neg +0.0505 [+0.0281, +0.0729]
constant, against running (runs of the paper): violation, % -20.6732 [-29.3369, -12.0095]; A_rule +0.0212 [-0.0160, +0.0583]; A_pos +0.0077 [-0.0362, +0.0516]; A_neg +0.0580 [+0.0321, +0.0840]
constant, against plugin (runs of the paper): violation, % -17.8669 [-34.8565, -0.8773]; A_rule +0.0214 [-0.0176, +0.0604]; A_pos +0.0084 [-0.0467, +0.0635]; A_neg +0.0448 [+0.0289, +0.0608]
falling, against moving average 1,048,576: violation, % -32.0086 [-51.0876, -12.9296]; A_rule +0.0346 [+0.0159, +0.0533]; A_pos +0.0320 [-0.0685, +0.1324]; A_neg +0.0661 [+0.0304, +0.1017]
falling, against moving average 65,536: violation, % -24.5889 [-49.9699, +0.7921]; A_rule +0.0272 [+0.0185, +0.0360]; A_pos +0.0404 [-0.0957, +0.1766]; A_neg +0.0277 [-0.0101, +0.0655]
## a tenth of the time: importance sampling against the final values of exact training, falling rate
falling: violation, % +2.2510 [-13.2166, +17.7186]; A_rule -0.0109 [-0.0353, +0.0136]; A_pos +0.0031 [-0.0642, +0.0704]; A_neg -0.0005 [-0.0158, +0.0147]
steps and seconds at a tenth of the time: [(4950, 33.0), (4950, 33.2), (4950, 33.5), (4950, 32.6), (4950, 32.6)][(4950, 32.0), (4950, 32.7), (4950, 33.9), (4950, 32.3), (4950, 32.3)]
## truth values that change: means
importance constant Sat 0.8878 A_rule 0.9650 A_pos 0.8438 A_neg 0.8547
importance falling Sat 0.9027 A_rule 0.9895 A_pos 0.8611 A_neg 0.8577
exact falling Sat 0.8811 A_rule 0.9707 A_pos 0.8456 A_neg 0.8268
importance two premises Sat 0.8084 A_rule 0.8672 A_pos 0.6625 A_neg 0.8956
