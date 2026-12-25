## 1. Rules versus learning. Which parts of code that you are currently writing could be “learned”, i.e., improved by learning and automatically determining design choices that are made in your code? Does your code include heuristic design choices (such as a hand-tuned threshold or priority rule)? 
### State one such decision as a mapping from inputs to outputs, and describe an input on which the heuristic fails.
Example: server monitoring and alerting code.
Heuristic design choice: `hand-tuned static threshold used to detect anomalies and trigger alerts, such as: if cpu_usage > 80: send_alert().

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
