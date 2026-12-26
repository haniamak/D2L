## 1. Rules versus learning. Which parts of code that you are currently writing could be “learned”, i.e., improved by learning and automatically determining design choices that are made in your code? Does your code include heuristic design choices (such as a hand-tuned threshold or priority rule)? 
### State one such decision as a mapping from inputs to outputs, and describe an input on which the heuristic fails.
Example: server monitoring and alerting code.
Heuristic design choice: hand-tuned static threshold used to detect anomalies and trigger alerts, such as: if cpu_usage > 80: send_alert().

#### Mapping (from inputs to outputs):
Input: A vector of current system metrics, such as $x = (\text{CPU usage}, \text{RAM usage}, \text{requests per second}, \text{hour of day}, \text{day of week})$.
Output: A binary decision $y \in \{0, 1\}$, where $0$ means normal operation (ignore) and $1$ means anomaly (send alert / trigger auto-scaling).

Input on which the heuristic fails:
False positive (unnecessary alert): A scheduled database backup runs every day at 3:00 AM, temporarily pushing CPU usage to 90% for five minutes while requests per second are near zero and latency is normal. The static rule fires a false alert even though the server is healthy.

False negative (missed failure): At 2:00 PM during peak traffic, a memory leak drives RAM usage to 99% and freezes the application, causing CPU usage to drop to 20%. Because CPU is below 80%, the heuristic stays silent despite an active outage.

### What data and labels might you collect to learn the desired behavior instead, what objective function would you minimize during training, and how would you evaluate the learned model against the heuristic?

#### Data and labels:

Input features: Collect historical time-series server logs (CPU, RAM, disk I/O, network throughput, request rate, error rate, and temporal features like hour of day and day of week), ideally aggregated over short rolling windows (e.g., last 5 minutes).

Labels: Assign a binary label $y \in \{0, 1\}$ to each window indicating whether a real incident, SLA violation, or slowdown occurred within the subsequent 10 minutes. These labels can be derived from historical error logs, uptime checks, or on-call engineer incident tickets.

#### Objective function:

Minimize weighted Binary Cross-Entropy (log loss) during training.

#### Evaluation against the heuristic:

1. Split the dataset chronologically (e.g., train on the first 8 months, validate/test on the most recent 2 months) to prevent data leakage from the future.

2. Run both the static threshold heuristic and the learned model on the held-out test set and compare:
3. Classification metrics: Precision, Recall, F1-score, and Area Under the Precision-Recall Curve (PR-AUC).
4. Operational metrics: Number of false alerts per day, percentage of real outages detected, and average lead time before an outage impacted users.

## 2. Problem formulations. Assign each task below to one of the formulations in this chapter (regression, classification, multi-label classification, object detection, sequence-to-sequence learning, clustering, or reinforcement learning), and state whether the model learns from a label, a reward, or neither:

1. Estimating the resale price of a used car from its age, mileage, and model. - REGRESSION, LABEL
2. Drawing a bounding box and category label around every traffic sign in a dashcam frame. - OBJECT DETECTION, LABEL
3. Assigning to each incoming support email every product area, from a fixed list, that the email concerns. MULTI-LABEL CLASSIFICATION, LABEL
4. Writing a one-paragraph summary of a news article. SEQUENCE-SEQUENCE, LABEL
5. Grouping genes by their expression patterns across many experiments when no groups are defined in advance. CLUSTERING, NEITHER
6. Adjusting a building’s heating every ten minutes to reduce energy use while keeping rooms comfortable, learning only from the energy readings and comfort complaints that follow each adjustment. - REINFORCEMENT, REWARD

## 3. Decision threshold. A classifier outputs the probability $p$ that a mushroom is a death cap. Eating a death cap incurs a loss of $L > 0$, and discarding an edible mushroom incurs a loss of $1$. Eating an edible mushroom and discarding a death cap incur no loss.

### a. Derive, as a function of $L$, the threshold on $p$ above which discarding the mushroom has a lower expected loss than eating it.
Let $p$ be the probability that the mushroom is a death cap (poisonous). The probability that the mushroom is edible is then $1 - p$.

We calculate the expected loss ($\mathbb{E}[\text{Loss}]$) for both possible actions:

Expected loss of eating the mushroom:
$$\mathbb{E}[\text{Loss} \mid \text{eat}] = p \cdot L + (1 - p) \cdot 0 = pL$$
Expected loss of discarding the mushroom:
$$\mathbb{E}[\text{Loss} \mid \text{discard}] = p \cdot 0 + (1 - p) \cdot 1 = 1 - p$$

Discarding the mushroom has a lower expected loss than eating it when:

$$\mathbb{E}[\text{Loss} \mid \text{discard}] < \mathbb{E}[\text{Loss} \mid \text{eat}]$$
$$1 - p < pL$$
$$1 < pL + p$$
$$1 < p(L + 1)$$
$$p > \frac{1}{L + 1}$$

Answer to (a):
The decision threshold is $p^* = \frac{1}{L + 1}$. Whenever the classifier predicts a death cap probability greater than this threshold, the optimal decision is to discard the mushroom.
 
### b. Evaluate the threshold for $L = 1$ and for $L = 1000$, and compare each threshold with the rule that simply picks the more probable class.
Evaluation for $L = 1$ and $L = 1000$

For $L = 1$:
$$p^* = \frac{1}{1 + 1} = \frac{1}{2} = 0.5$$
Comparison: The threshold is exactly $0.5$, which is identical to the rule that simply picks the more probable class. Because the costs of both types of errors are equal ($1$ vs. $1$), there is no reason to favor one decision over the other.

For $L = 1000$:
$$p^* = \frac{1}{1000 + 1} = \frac{1}{1001} \approx 0.001 \text{ (about } 0.1\%\text{)}$$
Comparison: This threshold is drastically lower than the $0.5$ rule. Simply picking the more probable class would tell you to eat the mushroom even if there were a 49% chance it is a death cap (because it is still "more likely" to be edible). The optimal decision threshold accounts for the massive asymmetry in error costs and instructs you to discard the mushroom as soon as the probability of it being poisonous exceeds roughly 0.1%.

## 4. Algorithms, data, and computation. Using Table 4.1, where $n$ is the dataset size (examples or tokens), $p$ is the parameter count of the largest model, and $c$ is the compute of one training run in floating-point operations:

### a. For each row, compute the parameters per datum $p/n$ and the compute per parameter $c/p$, and describe how these ratios evolved from 1970 to 2025.

a. Parameters per datum ($p/n$) and compute per parameter ($c/p$)

| Year | Dataset | $p/n$ | $c/p$ |
|---|---|---|---|
| 1970 | Iris | $10^{-1}$ | $10^{4}$ |
| 1998 | MNIST | $10^{0} = 1$ | $10^{8}$ |
| 2012 | ImageNet | $10^{2}$ | $10^{10}$ |
| 2020 | Web text | $10^{0} = 1$ | $10^{12}$ |
| 2025 | Web text | $10^{-1}$ | $10^{14}$ |

Evolution: $p/n$ rose from $10^{-1}$ to a heavily overparameterized peak of $10^{2}$ in 2012, then returned to $10^{-1}$ by 2025 as datasets scaled faster than model sizes. Meanwhile, $c/p$ grew steadily by 10 orders of magnitude, showing each parameter is trained with vastly more compute.


### b. A dense transformer that processes each token once spends roughly $6p$ operations per token ($2p$ in the forward pass and $4p$ in the backward pass), or about $6pn$ operations per pass over the data. Check this estimate against the 2020 and 2025 rows, and explain why it underestimates the 2012 ImageNet row (a convolutional network trained for roughly 90 passes over the images) by several orders of magnitude.

Checking the $6pn$ estimate:

2020: $6 \times 10^{11} \times 10^{11} = 6 \times 10^{22} \approx 10^{23}$ (matches Table 4.1).

2025: $6 \times 10^{12} \times 10^{13} = 6 \times 10^{25} \approx 10^{26}$ (matches Table 4.1).

2012: ImageNet: $6 \times 10^8 \times 10^6 = 6 \times 10^{14}$, underestimating $10^{18}$ by ~3-4 orders of magnitude. 

This happens because:
It was trained for ~90 passes (epochs) over the data (adding nearly 2 orders of magnitude, to $\sim 5 \times 10^{16}$).
Convolutional layers reuse the same weights across many spatial positions in each image, performing far more operations per parameter than a dense layer does per token.

### c. A method that compares every pair of training examples (as exact kernel methods do) stores an $n \times n$ matrix and requires on the order of $n^2$ operations. For each row, compute the memory required to store an $n \times n$ matrix at 4 bytes per entry, find the first row where that matrix no longer fits in a terabyte ($10^{12}$ bytes), and explain why these trends favored deep neural networks.
Memory for an $n \times n$ matrix :
| Year | Dataset | Memory ($4n^2$ bytes) | Size |
|---|---|---|---|
| 1970 | Iris | $4 \times 10^{4}$ B | 40 KB |
| 1998 | MNIST | $4 \times 10^{10}$ B | 40 GB |
| 2012 | ImageNet | $4 \times 10^{12}$ B | 4 TB |
| 2020 | Web text | $4 \times 10^{22}$ B | $4 \times 10^{10}$ TB |
| 2025 | Web text | $4 \times 10^{26}$ B | $4 \times 10^{14}$ TB |

First row exceeding 1 TB ($10^{12}$ B): 2012 (ImageNet) at $4 \text{ TB}$ ($4 \times 10^{12}$ bytes).

Why this favored deep neural networks: Exact kernel methods scale quadratically ($O(n^2)$) in memory and compute, making them intractable on large datasets. Deep neural networks trained via stochastic gradient descent scale linearly ($O(n)$) with dataset size and require fixed memory independent of $n$, letting them capitalize on massive datasets and compute

## 5 End-to-end training. Consider a driver-assistance system with three stages: a perception network trained to label each camera pixel as vehicle, pedestrian, or background (scored by the fraction of mislabeled pixels), followed by a hand-tuned motion planner and controller.

### a. Describe a pixel-labeling error by the perception network that barely changes the overall fraction of mislabeled pixels but causes the planner to choose a dangerous trajectory.
Mislabeling a distant pedestrian stepping into the lane (or a thin pole/cyclist directly ahead) as "background." Because a pedestrian far away occupies only a tiny fraction of the image (e.g., < 0.1% of pixels), the overall pixel error rate barely changes—yet the planner thinks the road is empty and fails to brake or swerve, causing a collision.

### b. If the planner and controller were also neural networks trained jointly end to end with the perception network, what data and single objective would be required, and why might engineers still prefer to keep modular stages?

Data required: Synchronized raw sensor inputs (camera frames, speed, etc.) paired with expert driving actions or a simulator with safety/driving rewards.

Single objective: Minimize the difference between the network's predicted control commands and the expert's actions.

Why engineers still prefer modular stages:
1. Interpretability & debugging: When an error happens, you can pinpoint whether perception, planning, or control failed.
2. Safety & verification: Hand-tuned planners allow hard mathematical safety guarantees (e.g., never cross a lane line or ignore an obstacle).
3. Data efficiency & reusability: Perception can be trained on huge labeled image datasets separately, without needing millions of miles of paired driving maneuvers.

## 6 Next-token prediction and pretraining. Consider a language model with a vocabulary of 100000 tokens pretrained on web text.
### a. State the problem formulation, input, output, and loss function in the terminology of this chapter, and explain why no manual labeling was required.
Problem: Self-supervised multiclass classification (next-token prediction).

Input: A sequence (context) of preceding tokens.

Output: A probability distribution over the $100,000$-token vocabulary (via softmax).

Loss function: Cross-entropy (negative log-likelihood) between the predicted distribution and the actual next token.

Why no manual labeling: The text itself provides the labels the token that actually appears next in the corpus serves as the ground-truth target.
### b. Give one task the model can perform after pretraining alone, and one task that requires subsequent fine-tuning or preference alignment.
After pretraining alone: Document completion or basic factual recall (e.g., continuing a sentence or paragraph naturally).

Requires fine-tuning/alignment: Following conversational instructions safely and helpfully (e.g., acting as a chatbot that refuses harmful requests).

## 7 Feedback loops in recommender systems. Suppose a recommender system is trained on last year’s clicks, deployed for a year, and then retrained on the clicks collected during deployment.

### a. Explain how the new training data differ from an unbiased sample of user preferences, giving an example of an item that the data will overstate and one that they will understate.
Clicks reflect exposure and position bias: users only click what the system chose to show them (especially at the top).

Overstated: A popular item repeatedly placed in slot #1 (gets clicks from visibility, not just quality).

Understated: A great niche or brand-new item that was never recommended (gets no clicks simply because it wasn't shown).

### b. Propose an online experiment during the deployment year that would detect and measure this feedback loop.

Run an A/B test where a small random fraction of users (e.g., 5%) receives randomized item recommendations. Compare those items' actual click-through rate (CTR) against the model's predictions: high CTR on rarely shown items reveals understatement, while lower CTR on heavily pushed items when moved down reveals overstatement.