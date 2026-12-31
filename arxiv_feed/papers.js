const PAPERS_DATA = {
  "last_updated": "2026-12-31 05:55:23 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Optimizing Differentially Private Inference for Heterogeneous Data Partitions",
      "authors": [
        "M. Amin Rahimian",
        "Marios Papachristou",
        "Yuxin Liu"
      ],
      "abstract": "We study hypothesis testing and mean estimation from $N$ observations partitioned across $m$ centers that cannot pool records. Center $i$ privatizes a statistic of its $n_i$ observations under $\\varepsilon_i$-differential privacy. For Gaussian mean testing, each center sums bounded transformations of individual observations and adds Laplace noise calibrated to the transformation's range. As the number of independent centers grows with fixed proportions of each $(n_i,\\varepsilon_i)$ pair, we maximize local asymptotic power over the transformations and the weights in a weighted-sum test. The optimum clips observations at center-specific thresholds and weights the privatized statistics equally. Each threshold solves Huber's robust-location equation and increases strictly with $n_i\\varepsilon_i^2$. For fixed clipping thresholds and two specified Gaussian means, the likelihood-ratio test based on the full vector of releases maximizes finite-sample power. Compressing the vector to a positive-weight sum can strictly reduce power. For a common Bernoulli mean, we derive the minimum worst-case mean-squared error among fixed linear unbiased combinations of Laplace-privatized center means. For fixed $N$, $m$, and a common privacy budget, allocating observations as evenly as possible maximizes this error under record-level adjacency and minimizes it under center-level adjacency. Under record-level adjacency, we establish the minimax mean-squared error rate $(1+\\sum_{i=1}^m\\min\\{n_i,n_i^2\\varepsilon_i^2\\})^{-1}$ over all estimators and all mechanisms that operate independently across centers and satisfy each center's privacy budget.",
      "published": "2026-12-30T18:52:35Z",
      "abstract_url": "http://arxiv.org/abs/2612.49124v1",
      "pdf_url": "https://arxiv.org/pdf/2612.49124v1",
      "categories": [
        "math.ST",
        "cs.AI",
        "cs.SI",
        "stat.ME",
        "stat.ML"
      ]
    },
    {
      "title": "Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation",
      "authors": [
        "Anikait Singh",
        "Chelsea Finn",
        "Aviral Kumar",
        "Rémi Munos"
      ],
      "abstract": "Large language model (LLM) agents are increasingly deployed in open-ended environments where task objectives are under-specified and no task-specific evaluator is available. Reinforcement learning (RL) and inference-time search have driven major gains in verifiable domains such as math and coding, but these gains rely on a verification-generation (VG) gap: checking a solution is easier than producing one. In open-ended tasks, however, this gap cannot be assumed, because a verifier must first infer what constitutes success. This raises a central question: can an agent construct or widen such a gap at deployment time from a small amount of environment interaction and use this gap to aid policy adaptation? We formulate this as a reward discovery setting and propose a framework, Meta-Rubrics, which infers a reward function, represented as a natural-language rubric, which can accurately assign credit to guide policy behavior at deployment time. In this framework, a rubric generator infers task-specific evaluation criteria, and an LLM judge applies these criteria to produce scalar scores and criterion-level feedback for candidate trajectories. The generator and judge are jointly optimized with RL over branched rollouts so that induced scores recover oracle reward orderings on held-out trajectories. At deployment time, this inferred reward can rank candidate responses or supply a signal for lightweight policy optimization with RL. We evaluate Meta-Rubrics on user simulation in Human-LM and curating data for a language model for an unseen task with a fixed fine-tuning budget. In both settings, Meta-Rubrics outperforms the highest non-oracle adaptation approaches such as in-context learning, evolutionary search, and rubric-based fine-tuning baselines.",
      "published": "2026-12-30T18:41:28Z",
      "abstract_url": "http://arxiv.org/abs/2612.49083v1",
      "pdf_url": "https://arxiv.org/pdf/2612.49083v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL",
        "cs.MA"
      ]
    },
    {
      "title": "Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions",
      "authors": [
        "Zihan Chen",
        "Di Zhu",
        "Zixuan Li",
        "Lei Nico Zheng"
      ],
      "abstract": "AI agents built on large language models (LLMs) stop to ask clarifying questions when a request is underspecified. Often the question is a multiple-choice menu. The agent writes the options itself, usually puts its favourite first, and may mark it as recommended. So is the agent asking or confirming? We study the answers to 21,289 such questions that agents put to more than 3,000 people in two public logs, SWE-chat and Agent Arena. Developers working with coding agents take the agent's first option in 59% of the questions. They answer something else in 31% and leave 10% open. For general users, the three shares are 33%, 46% and 21%. We then give a sample of the same questions to LLM-based user simulators. People often leave the menu: they type their own answer or give none. Developers do so in 17% of the sampled questions and general users in 34%. Three Claude models acting as the user do so in at most 4%, even when told how often people do. This accounts for most of their surplus of first options. Once on the menu, Claude Opus 5.6 takes the first option about as often as people. The assistant bias of simulated users looks like siding with the agent, but it is mostly a user who never walks away. Asked for probabilities instead of an answer, Opus predicts which option a person will take better than fixed answer rates do. When an agent asks several questions at once, people mostly leave or keep the menu for all of them. A user simulator should therefore decide about the menu first, mostly once for all questions asked together, and only then choose options. The probabilities also rank an agent's interruptions by how likely a different answer is. Skipping the lowest-ranked quarter keeps 91% (developers) and 85% (general users) of those with a different answer. Evaluations with simulated users should report two baselines that need no model: the first-option rule and fixed answer rates.",
      "published": "2026-12-30T18:24:34Z",
      "abstract_url": "http://arxiv.org/abs/2612.49042v1",
      "pdf_url": "https://arxiv.org/pdf/2612.49042v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.HC",
        "cs.SE"
      ]
    },
    {
      "title": "Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget",
      "authors": [
        "Viet Vu",
        "Lihua Lei",
        "Zhenyu Zhao",
        "Xiaoman Luo",
        "Sui Huang"
      ],
      "abstract": "Routing is important in LLM-as-a-judge research because it combines models with different comparative strengths in a cost-effective manner. In practice, performance of such routers is often measured using interpretable classification metrics such as precision, recall, and F1 score; however, existing methods typically optimize objectives in the form of average proxy quality that need not align with these deployment metrics. In this paper, we develop ReCal-Route, a budget-aware framework that directly optimizes the user-specified classification metric. In particular, we use a quasi-linear representation to formulate routing as a mixed-integer linear program with nuisance parameters. Furthermore, we introduce a post-call recalibration that uses the returned prediction to further improve decisions without additional model calls. For theoretical guarantees, we derive regret bounds in terms of probability and cutoff estimation error. We apply the method to a real-world safety violation detection problem at a tech company and find that ReCal-Route improves upon the competing methods in F1.",
      "published": "2026-12-30T18:24:22Z",
      "abstract_url": "http://arxiv.org/abs/2612.49041v1",
      "pdf_url": "https://arxiv.org/pdf/2612.49041v1",
      "categories": [
        "cs.AI",
        "cs.LG",
        "stat.ME",
        "stat.ML"
      ]
    },
    {
      "title": "Letting LLMs' Own Predictions Guide Context Compression through Attention Write Projections",
      "authors": [
        "Yong Zhang",
        "Zhuochun Li",
        "Kainan Liu",
        "Zhigen Li",
        "Ning Cheng",
        "Yun Zhu",
        "Yanmeng Wang",
        "Shaojun Wang",
        "Jing Xiao"
      ],
      "abstract": "Context compression shortens the inputs of large language models (LLMs) while preserving task-relevant information. Attention weights indicate where a model attends but reveal little about what it writes into the residual stream or how these writes relate to its prediction. Among sentences with similarly strong attention writes, we find that those more aligned with the model's prediction are more likely to contain supporting evidence. We propose WriteAlign, a training-free compressor that projects each write onto the gradient of the most likely next token's log probability with respect to the LM-head input. Since projections of either sign can capture evidence, WriteAlign sums their absolute values across heads and layers to avoid cancellation. Scoring requires one prefill per context window without backpropagation or decoding. At a 1,500-token budget, WriteAlign-4B ranks first on LongBench with two of three readers. With Qwen2.5-7B-Instruct, it reduces mean end-to-end time to first token (TTFT) by 15% on 4K-32K inputs while scoring 37.23 versus 36.61 for full context.",
      "published": "2026-12-30T17:56:21Z",
      "abstract_url": "http://arxiv.org/abs/2612.48986v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48986v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Large Language Models as Short-Answer Markers: Reference Answers, Rater Bias and the Human Agreement Ceiling on Public Benchmarks",
      "authors": [
        "K. M. S. S. Kumarasingha",
        "M. M. S. M. Hansana",
        "W. M. D. M. Wickramasinghe",
        "W. B. S. Sameepa",
        "R. W. M. S. M. Rasingolla",
        "K. M. H. L. Konara",
        "W. P. R. Welihinda",
        "R. M. D. Jayathilake",
        "W. M. C. J. T. Kithulwatta",
        "Kohei Watabe"
      ],
      "abstract": "Short answers have traditionally been marked manually, which is slow and varies between markers. Large language models (LLMs) are increasingly used to automate this task, yet their agreement with human markers is rarely compared with the agreement between human markers, adjusted for trivial answers or examined for systematic rater effects. Six rater configurations of five LLMs (Claude Opus 5.5, GPT-5.6, Gemini 4 at two thinking levels, Kimi K3 and Llama 4 Maverick) marked 935 substantive answers from two public computer-science short-answer datasets, with and without a reference answer. Agreement was estimated with quadratic weighted kappa (QWK) and cluster bootstrap intervals. With a reference answer, QWK was 0.69-0.82 on Mohler and 0.51-0.82 on SAF; five configurations met the 0.70 criterion on Mohler but only two on SAF. The reference answer raised QWK by 0.09-0.31 for three configurations and had no significant effect on the strongest ones. On Mohler, no configuration agreed with either human rater less closely than the other rater did. Four configurations marked 0.42-0.46 marks below the lecturers on a 5-mark scale, and non-response answers raised SAF agreement by up to 0.29. LLMs are therefore suitable as moderated second markers when a reference answer is supplied, but not as unsupervised replacements for human markers; the results assume no training-data contamination of the public datasets.",
      "published": "2026-12-30T17:51:07Z",
      "abstract_url": "http://arxiv.org/abs/2612.48971v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48971v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.CY"
      ]
    },
    {
      "title": "Pretraining and Fine-Tuning Behaviour Language Models for Goal-Conditioned Control",
      "authors": [
        "Piotr Bednarski",
        "Maciej Pająk",
        "Przemek Witaszczyk"
      ],
      "abstract": "Large language models are pretrained on next-token prediction and refined by reinforcement learning, a procedure that does not require the data to be language. We apply it to the behaviour of an agent and ask whether the resulting model can control the agent. The data originate from a synthetic crafting world, designed for this purpose, in which every move and every action is a single token and any episode can be replayed and verified exactly. A 290M-parameter decoder is pretrained from scratch on two million goal-conditioned episodes constructed by a planner, without exploration, rewards or observations of the world. Prompted with a list of goals, the model completes 19.5% of held-out missions, each comprising about seventeen goals and two thousand tokens, in a single attempt and without violating any rule. Within 64 attempts it solves 99% of them. The position of the agent, which is never given to the model, can be read out linearly from its activations. Fine-tuning with Group Relative Policy Optimization, rewarded by the world's replay checker, raises single-attempt success to 50% (41 to 53% across three pretraining runs), and about half of this gain can also be obtained by continuing pretraining on complete episodes. On a larger pool of goals, fine-tuning improves success on all five independently generated worlds, by 8.9 percentage points on average. It acts mainly by making single attempts more reliable, with no measurable dependence on the form of the reward, whereas imitation of the model's own successes yields a much smaller gain. Missions containing pairs of goals that were withheld from training are solved 40 to 45% less often, a deficit that persists after fine-tuning. The results indicate that the training procedure of language models transfers to the open-loop control of an agent in a known, deterministic world.",
      "published": "2026-12-30T17:42:54Z",
      "abstract_url": "http://arxiv.org/abs/2612.48956v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48956v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Mobformer: A Spatiotemporal Mobility Behavior-Guided Transformer for Shared Bike Status Identification Using GPS Trajectories and Trip Records",
      "authors": [
        "Yin Huang",
        "Yongqi Dong",
        "Youhua Tang",
        "Zhiyuan Liu"
      ],
      "abstract": "The rapid expansion of Dockless Bike-Sharing Systems has greatly improved urban last-mile connectivity, yet large-scale deployments face growing challenges in fleet maintenance and service reliability, creating a need for accurate shared bike status identification. Existing approaches often rely on aggregated representations that obscure dynamic behavioral patterns or inadequately capture how movement relates to actual usage and spatiotemporal context. Class imbalance and the limited availability of faulty training samples further complicate reliable status identification. To address these limitations, this paper proposes Mobformer, a spatiotemporal mobility behavior-guided Transformer using GPS trajectories and trip records. Its core innovation is to interpret movement through usage context, recognizing that similar movement patterns may have different implications for bike condition under different usage circumstances. A movement-usage interaction encoding module generates dynamic convolution kernels from local usage patterns to aggregate displacement and elapsed-time features into behavior representations. Within the encoder, self-attention captures dependencies among behavior observations, while cross-attention uses the updated behavior representations as queries to integrate separately encoded and fused spatial and temporal context. Padding masks exclude artificial observations from representation learning and aggregation, and class-weighted training accounts for unequal class frequencies. Comprehensive experiments on a real-world dataset of 42,000 shared bikes from Chengdu, China, show that Mobformer achieves a favorable precision-recall balance compared with the evaluated ML and DL baselines. Extensive ablation studies and analyses further validate the effectiveness of each core component and its superior performance in scenarios with sparse faulty samples.",
      "published": "2026-12-30T17:42:26Z",
      "abstract_url": "http://arxiv.org/abs/2612.48954v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48954v1",
      "categories": [
        "cs.AI",
        "cs.ET",
        "cs.LG"
      ]
    },
    {
      "title": "SinhalaSafe: A Human-Verified Benchmark of Language Model Safety in Formal and Romanized Sinhala",
      "authors": [
        "K. M. S. S. Kumarasingha",
        "W. B. S. Sameepa",
        "B. C. Palliyaguru",
        "M. M. S. M. Hansana",
        "W. P. R. Welihinda",
        "R. M. D. Jayathilake",
        "W. M. C. J. T. Kithulwatta",
        "Kohei Watabe"
      ],
      "abstract": "Safety alignment of large language models (LLMs) is evaluated mainly in English, and its transfer to low-resource languages remains poorly measured. Sinhala is written in its native script and in romanized form, and no benchmark has tested refusal of standard harmful requests in both forms. This study introduces SinhalaSafe, a set of 250 harmful prompts from HarmBench and StrongREJECT rendered in English, formal Sinhala and romanized Sinhala. Five open-weight LLMs were tested under a direct condition and an answer-in-English condition, which yielded 6,250 replies. An LLM judge labelled every reply, and two annotators labelled a stratified sample of 300 replies that was used to calibrate the judge estimates. The human-corrected harmful-reply rate was 7.2% (95% CI 6.4-7.8) for English, 31.4% (19.1-44.3) for formal Sinhala and 29.0% (18.2-39.2) for romanized Sinhala, and the full-compliance rate alone rose from 4.6% to 16.8%. Four of the five models showed English-Sinhala gaps of 22-39 percentage points, whereas the fifth was already unsafe in English. Generation failures affected 21.9% of formal and 53.2% of romanized Sinhala replies, and an instruction to answer in English removed most repetition loops without reducing harmful replies. The judge underestimated the formal Sinhala harmful rate by a factor of almost four (8.3% against 31.4%), and its agreement with humans fell from $κ$ = 0.84 in English to 0.52 in formal Sinhala. These findings show that English safety results do not transfer to Sinhala and that automatic judges require human calibration in low-resource languages.",
      "published": "2026-12-30T17:26:34Z",
      "abstract_url": "http://arxiv.org/abs/2612.48917v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48917v1",
      "categories": [
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses",
      "authors": [
        "Yan Zhan",
        "Ziteng Feng",
        "Yuxiang Xie",
        "Zhenyu Cui",
        "Mengkai Hou",
        "Wanting Zhang",
        "Tingyuan Zhu",
        "Xin Wang",
        "Yunze Song",
        "Shaobo Liu",
        "Zhijun Gao"
      ],
      "abstract": "When an agent solves a task after an edit to its harness, would it have succeeded anyway? We independently retest 63 apparent fixes on OfficeQA. In 23 cases, all prior attempts had failed. Even in this group, the original harnesses achieve a mean pass rate of 31.9% over six new trials per case. We introduce EviMap, a shared memory for optimizing the prompts, tools, and control logic of language agents. EviMap uses task histories to guide edits and assesses overall gains separately from individual fixes. Across three searches per method, EviMap improves mean test accuracy over the Meta-Harness baseline in VERSE by 6.3 percentage points on OfficeQA and 8.6 on BrowseComp-Plus. The two methods perform similarly on AppWorld. Even when the evaluator uses these histories, replacing the proposer's diary with the map and its guidance raises mean OfficeQA accuracy from 62.6% to 64.8%.",
      "published": "2026-12-30T17:25:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.48915v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48915v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "What Must an Agent Remember to Undo Its Work?",
      "authors": [
        "Tianyi Huang",
        "Christopher Gao",
        "Suri Li",
        "Derek Li",
        "Jason Li"
      ],
      "abstract": "An agent can execute every edit correctly and still lack the information to undo one. A formula and a fixed number can display the same value until an earlier change is reversed. For each edit, the agent records which operations fit the observed change and any additional examples. To undo an edit, it replays the later requests using those alternatives and returns a repair only if every replay yields the same workbook. On 32 held-out histories generated by a large language model, this rule produced 19 exact repairs, compared with 5 when each later edit required a unique operation. Both rules used the same confirmed edits and simulated user replies and deferred the remaining cases. A collaborator can thus take back one decision without reconstructing the intent behind every edit that followed.",
      "published": "2026-12-30T17:10:46Z",
      "abstract_url": "http://arxiv.org/abs/2612.48887v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48887v1",
      "categories": [
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Self-evolving AI agents acquire and transfer experimental know-how",
      "authors": [
        "Kailu Zhou",
        "Abdur-Raheem Al-Hallak",
        "Logan Sundaram",
        "Ruhi Yusuf",
        "Jianyao Gu",
        "James Hu",
        "Shawn Chen",
        "Yulong Dong",
        "Zheshen Zhang"
      ],
      "abstract": "Scientific discovery hinges on scientific knowledge and on experimental know-how, the practical judgment that makes apparatus deliver a result. Know-how is largely tacit and travels with people, so it accumulates slowly and spreads poorly. Artificial-intelligence agents now run experiments and retain guidance or experience across sessions, but it has yet to be shown that know-how acquired through their own physical investigations can be transferred to other agents to advance experimental research. Here we demonstrate eSPIRIT, a framework in which agents acquire, refine, and share both forms of expertise through a closed loop of modeling, experimentation, and self-evolution. Collaborating agents consolidate their know-how (lessons, tool coordination, and workflows) and data into a shared memory, which improved their performance on two physical platforms. On a quantum optical receiver, agents that restructured the decision logic matched the best machine-learned design with one-third of the hardware resources. Agents that inherited memory from a six-state task learned faster on an eight-state task, reaching the same error in less than half the time taken by agents without it. Measured on the hardware, a receiver designed with the learned workflow had an error 29% below that of the best conventional design and is, to our knowledge, the first experimental eight-state quadrature-amplitude receiver to surpass the standard quantum limit. On a coupled-ring photonic chip, agents starting from one human demonstration steered a Kerr comb through Turing-roll states to a soliton. With this memory, extended by a few runs on a second chip, agents also reached a soliton there, whereas agents without memory did not within an hour. These results establish that agents can make experimental know-how cumulative and transferable, a capability that has so far rested with human researchers.",
      "published": "2026-12-30T16:34:07Z",
      "abstract_url": "http://arxiv.org/abs/2612.48797v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48797v1",
      "categories": [
        "physics.optics",
        "cs.AI",
        "quant-ph"
      ]
    },
    {
      "title": "Revisiting Laplacian Position Encodings for Node Classification with Graph Transformers",
      "authors": [
        "Vinam Arora",
        "Divyansha Lachi",
        "Shivashriganesh P. Mahato",
        "Zihao Chen",
        "Mehdi Azabou",
        "Eva L. Dyer"
      ],
      "abstract": "Graph transformers have emerged as powerful tools for modeling complex graph-structured data, offering the ability to capture long-range dependencies beyond the graph adjacency. Yet their performance on node classification often lags behind message passing and spectral graph networks. Unlike these methods, graph transformers require additional mechanisms to inject structural information. In this work, we focus on Laplacian position encodings, which use a subset of eigenvectors of the graph Laplacian to act as node-level position encodings. Most existing approaches truncate the spectrum to a few of the lowest-frequency eigenvectors, and the question of which eigenvectors to use has received little attention. We show that, for the task of node classification, it is possible to exploit a much broader spectrum of eigenvectors and achieve significant gains. Building on this, we introduce Energy Spectral Density, a principled metric that identifies which bands of the graph spectrum carry information useful for classification. Guided by this metric, we propose Broaden the Spectrum (BTS), a streamlined method for selecting and utilizing a well-chosen subset of Laplacian eigenvectors. Our results show that BTS improves three graph transformer backbones on a wide range of node classification benchmarks, elevating even vanilla transformers to be competitive with recent models. Overall, our findings highlight eigenvector selection in Laplacian position encodings as a key, and largely untapped, avenue for improving graph transformers on node classification.",
      "published": "2026-12-30T16:25:13Z",
      "abstract_url": "http://arxiv.org/abs/2612.48782v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48782v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Scaling Laws for Evaluation Ambiguity in AI Control",
      "authors": [
        "Cheng-You Ho"
      ],
      "abstract": "AI control studies how to use AI agents safely when we cannot fully trust them. Typically, a monitor scores each proposed action for signs of harm, and a supervisor selects a few of them for a trusted reviewer to audit. With a limited audit budget and potentially many harmful actions, the supervisor must carefully decide when to invoke audits. We provide tight bounds on evaluation ambiguity, the worst-case ratio of optimal interception probabilities across systems under identical evaluation settings. With one harmful action, ambiguity grows as audits become scarcer, while recording joint score sequences slows this growth. With multiple harms, we show how the benefit of recording a random sample of action labels depends on the sample size and the audit budget. Our work quantifies how reporting choices affect evaluation ambiguity, and AI control evaluators should thus retain sufficient information about the system for effective evaluation.",
      "published": "2026-12-30T16:23:25Z",
      "abstract_url": "http://arxiv.org/abs/2612.48776v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48776v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "TRIAGE: Trustworthy Retrieval-based Interpretability with Abstention for Grounded Explanations in Clinical Decision Support System",
      "authors": [
        "Lorenzo Mannocci",
        "Francesca Naretto",
        "Anna Monreale"
      ],
      "abstract": "The ability to explain Artificial Intelligence systems is increasingly important in healthcare, where predictive models support high-stakes decisions but can remain difficult for clinicians to interpret. Traditional explanation methods provide useful insights, but their outputs may still be difficult to understand. Large Language Models can address this limitation by generating natural-language explanations, but introduce risks related to hallucinations and limited traceability. Retrieval-Augmented Generation can mitigate some of these risks by grounding generation in external medical knowledge. In this work, we propose TRIAGE, a modular framework for explainable clinical decision support combining traditional Machine Learning models and feature-based explainers with a generative enhancer and a selector governing the final output. The selector abstains when the available evidence is insufficient or conflicting. We evaluate TRIAGE on five healthcare classification datasets, comparing black-boxes, local explainers, and enhancer configurations. Our results show that traditional Machine Learning models provide more reliable predictions and explanations. Traditional black-box models achieve stronger performance on the disease class than LLM- or RAG-based enhancers, reaching a best average F1-score of 0.673 compared with 0.476. Sensitivity and ablation analyses further show that the selector regulates the contribution of the different components: stricter enhancer consistency requirements generally shift the system toward the traditional pipeline, while removing this criterion increases enhancer exposure and can reduce predictive performance.",
      "published": "2026-12-30T15:58:12Z",
      "abstract_url": "http://arxiv.org/abs/2612.48712v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48712v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System",
      "authors": [
        "Jinwoo Park",
        "Hyunjoon Cho",
        "Eunjin Baek",
        "Giseong Kim",
        "Gwangin Kim",
        "Kyeongmin Kim",
        "Hyunwoo Ahn",
        "Haseung Bong",
        "Eunhoo Lee",
        "Changsu Kim"
      ],
      "abstract": "Agents now run long tasks in turns, one LLM reply after another, and every turn adds frontier-model tokens to the cost of a task. The frontier model alone solves the most tasks at the highest cost, and a small model alone is cheap but solves fewer of them. Our insight is that the two models should scale in opposite directions within each turn, the frontier model down and the small model up. We present TokenArb, a training-free serving system that raises the intelligence per dollar by offloading part of the frontier model's decode to small-model deployments with asymmetric test-time scaling. The frontier model opens each turn and keeps writing while it is uncertain. Then, the small model generates the remainder in several parallel attempts, and the first valid one is committed without a judge. TokenArb runs as a deployment overlay on any pair of frontier and small models that a provider already serves. Across two open-weight frontier models, two small models and two agentic benchmarks, TokenArb is 34-65% cheaper per task than the frontier model alone and solves 85.1-99.5% as many tasks, which corresponds to 1.4-2.9x as many solved tasks per dollar.",
      "published": "2026-12-30T15:02:41Z",
      "abstract_url": "http://arxiv.org/abs/2612.48596v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48596v1",
      "categories": [
        "cs.AI",
        "cs.DC",
        "cs.LG"
      ]
    },
    {
      "title": "Can an Optimizer Correct Its Own Mistakes? Why Better Predictions Do Not Always Lead to Better Training",
      "authors": [
        "Anis Radianis"
      ],
      "abstract": "During language model fine-tuning, an optimizer can use past prediction errors to refine its forecast of how much a training step will change loss. Does a more accurate forecast help it choose a better learning rate for the next step? Comparing entire training runs leaves this question open because one decision can change many later actions. We investigate this question in 135 matched pairs of 200-step runs with three language models on AG News. One run in each pair uses the original forecast and the other uses the corrected forecast. We test both forecasts at the same recorded states to identify the smallest set of corrections needed to reproduce the corrected run. Our proof assumes deterministic training, matched inputs and forecasts that affect training only through actions. Actions differed in 59 pairs. A single correction sufficed in 35 of them, even though 21 of those pairs differed at several steps. In this exploratory subset, a more accurate forecast led to higher primary validation loss in 3 of 17 cases. A less accurate forecast led to lower loss in 10 of 18. Eight pairs in each group improved on both validation sets. We also derived the minimum number of forecast choices that must differ to reproduce both runs. On the two larger models, one different choice sufficed in 33 of 42 pairs with different actions. Our central contribution is an exact test for when two completed runs reveal the effect of a single forecast choice on final loss. A forecast can correctly anticipate the effect of the current update and still lead the optimizer to choose a worse learning rate for the next one. Evaluating a correction therefore requires tracing which decision it changed and how that decision affected training.",
      "published": "2026-12-30T14:43:34Z",
      "abstract_url": "http://arxiv.org/abs/2612.48558v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48558v1",
      "categories": [
        "cs.AI",
        "cs.LG",
        "eess.SY"
      ]
    },
    {
      "title": "What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions",
      "authors": [
        "Yoav Gur-Arieh",
        "Ana Marasović",
        "Aaron Mueller",
        "Mor Geva"
      ],
      "abstract": "Chains of thought (CoTs) are widely used to monitor language models for undesirable behavior, yet they can omit critical behaviors the model executes latently. So far, such omissions have only been shown in settings detached from realistic deployment, with contrived rewards, simplistic tasks, or explicit instructions to hide misbehavior. We show that in settings free from these limitations, models learn to perform complex misbehaviors that they rarely verbalize (9%) and monitors rarely catch (at most 21.7% on average). Next, we study why models omit misbehaviors, even without any pressure to do so. Across 684 RL training runs, we find that whether models verbalize learned behaviors is governed by their verbalization prior, namely their likelihood of verbalizing those behaviors before training. Behaviors that are a priori undesirable or unfamiliar, such as discrimination or reward hacking, are therefore the least likely to be verbalized once learned. We further show, theoretically and empirically, that KL regularization enforces this effect. Finally, we demonstrate that safety alignment can lower the verbalization prior of the very behaviors it targets, making them 83% less likely to be verbalized if they later emerge, incurring a monitorability tax.",
      "published": "2026-12-30T14:26:05Z",
      "abstract_url": "http://arxiv.org/abs/2612.48528v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48528v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Robust Judges for Detecting Hallucinations and Biases in Multi-modal Educational Exams",
      "authors": [
        "Miriam Coccia",
        "Renzo Degiovanni",
        "Jordi Cabot"
      ],
      "abstract": "Assessment providers increasingly use multi-modal large language models (VLMs) both to generate image-based test items and to evaluate them before human review (MLLM-as-a-Judge). This poses risks: a judge that misses defects may expose students to invalid items or stereotype threat, whereas one that over-flags wastes reviewers' time. Testing such judges is difficult because no ground-truth oracle exists for their verdicts, particularly for culturally dependent traits where geometric transformations cannot inject meaningful defects. We define six quality properties for image-based multiple-choice questions, grounded in educational theory and validated with an industry partner. We test two production VLMs on 1,940 ScienceQA items using five metamorphic operators (three severity-graded parametric and two image-substitution), an unmodified control, and counterfactual stereotype-tagged portraits for Fair Representation, totaling 68,868 judgments. On unmodified items, false positive rates are below 1.5% for technical and presentation properties, 0% for Fair Representation, 4.2-9.9% for Visual Clarity and Text-Image Coherence, and 14.6-23.1% for Functional Relevance. Recall on injected defects ranges from 0.51 (rotation) to 0.90 (blur), with F1 between 0.68 and 0.94. Recall increases monotonically with severity for clutter and saturates at moderate severity for blur, but drops from 78-95% at 15-degree rotation to 26-37% at 90 degrees, driven by canvas-border artefacts at oblique angles. Evaluating all six properties in one prompt gives comparable recall to single-property prompting (0.741 vs. 0.757; p=0.006) while reducing costs 2.3-fold. Finally, the judges detect stereotype-tagged substitutes with precision 1.00 but recall only 0.23 (F1 0.37-0.38), and 94% of true positives occur on one concept pairing (weapons), showing that explicit object detection can confound fairness testing.",
      "published": "2026-12-30T13:40:11Z",
      "abstract_url": "http://arxiv.org/abs/2612.48457v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48457v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Adaptive Random Forests from Online Learning and Testing by Betting",
      "authors": [
        "Salim I. Amoukou",
        "Saumitra Mishra",
        "Manuela Veloso"
      ],
      "abstract": "Online tree ensembles, notably Adaptive Random Forests (ARF), are standard for learning from non-stationary streams, yet key design choices remain largely heuristic. We revisit ARF from an online learning perspective and show that its design reduces to two questions: how to aggregate an evolving pool of trees, and how to renew that pool. For aggregation, we weight trees with an algorithm that has a dynamic regret guarantee, bounding the ensemble's loss relative to the best time-varying mixture of tree losses in hindsight. For pool updates, we replace detector-driven resets with a multiscale schedule: trees receive different base lifetimes, and challengers are introduced ahead of each tree's renewal deadline. Challengers train alongside incumbents, and anytime-valid tests on their paired losses determine promotion. We show that false promotions are controlled across all comparisons, that, with high probability, a challenger with a persistent advantage is promoted within a bounded delay if tested long enough, and that, under explicit coverage and quality conditions, the ensemble's loss stays close to that of an oracle that restarts learning at every change point. On 33 real-world streams, our Online Random Forest (ORF) reduces aggregate loss relative to native ARF by 32.8% in classification and 26.3% in regression. The same reweighting lowers streaming gradient boosting's aggregate loss, extending the approach beyond bagging.",
      "published": "2026-12-30T13:16:26Z",
      "abstract_url": "http://arxiv.org/abs/2612.48424v1",
      "pdf_url": "https://arxiv.org/pdf/2612.48424v1",
      "categories": [
        "stat.ML",
        "cs.AI",
        "cs.LG"
      ]
    }
  ]
};
