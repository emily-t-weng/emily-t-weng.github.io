const PAPERS_DATA = {
  "last_updated": "2026-12-02 21:13:50 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Knowing Where Is Not Enough: Evaluating Multimodal Evidence Acquisition in Search Agents",
      "authors": [
        "John Lau",
        "Ziheng Tan",
        "Chenyu Lu",
        "Sing Wing Shu",
        "Ben Fei",
        "Qiushi Sun",
        "Hao Zhu",
        "Qifeng Chen"
      ],
      "abstract": "Agentic search enables agents to discover relevant sources and acquire evidence to support reasoning, planning, and decision-making. End-to-end evaluations combine these abilities, making failures after source discovery difficult to diagnose. As such, we introduce InSite-Bench, comprising 802 tasks across 145 real-world websites. Each task specifies a starting URL and source boundary for studying evidence acquisition within a site. We measure task success across representative large language models (LLMs) and agent harnesses and inspect selected trajectories for acquisition failures. Our analysis shows that agents can reach the right resource yet fail to inspect the views or moments needed to answer the question. These findings point to evidence selection and observation coverage as practical targets for improving search agents and motivate examining acquisition behavior alongside answer quality. We will open-source the evaluation code soon. The benchmark dataset is available at https://huggingface.co/datasets/John1208/InSite-Bench.",
      "published": "2026-12-01T18:59:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.02456v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02456v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "WASD: Writing Agents Steer Dreams",
      "authors": [
        "Xi Lin",
        "Zhixu Li",
        "Wenqian Zhang",
        "Zhenghao Ni",
        "Dayong Fang",
        "Jiachen Li"
      ],
      "abstract": "General-purpose agents offer strong spatial and task reasoning but are too slow for closed-loop control; robotic foundation models (RFMs) act at the control rate but struggle in out-of-distribution states. Combining them is a natural choice but requires a lightweight interface for agents to reliably steer the RFM. We introduce Writing Agents Steer Dreams (WASD), which steers a World Action Model (WAM) by selectively rewriting its imagined future. This interface works across WAMs, improving recovery success by 15.3% absolute over the same correction in language. WASD has two variants: WASD-Zero and WASD-Tune. In WASD-Zero, the agent reads and edits predicted futures once before and once during execution, without retraining. On LIBERO-Recover, it raises OpenWAM from 52.2% to 67.0% and Cosmos from 42.7% to 61.4%, matching oracle guidance with over 40 times fewer tokens than an agent harness. However, even with oracle guidance throughout execution, some failures remain unresolved, suggesting that guidance alone cannot compensate for missing specific execution skills. WASD-Tune therefore additionally incorporates automatically generated successful guided rollouts and a small amount of agent-generated skill data into post-training and calibrates the applicability of runtime guidance, reaching a state-of-the-art 71.8% and exceeding naive post-training (50.1%). Real-robot experiments further demonstrate the effectiveness of the approach. Project website: https://wasd-tasl.github.io/ .",
      "published": "2026-12-01T18:59:27Z",
      "abstract_url": "http://arxiv.org/abs/2612.02446v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02446v1",
      "categories": [
        "cs.RO",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Evaluating Open-Ended Decision-Making with LLM-as-Environment",
      "authors": [
        "Caroline Choi",
        "Neil Band",
        "Nick Rui",
        "Sandra Yang",
        "Zeyneb Kaya",
        "Ludwig Schmidt",
        "Tengyu Ma"
      ],
      "abstract": "We study how well large language models (LLMs) make long-term, open-ended decisions, from career choices to business strategy. We call these \\textit{fuzzy decision problems}: sequential decisions whose outcomes depend on many aspects of the situation in complex ways that cannot be specified with hard-coded rules. Evaluating such decisions requires either having an LLM actually make real-world decisions and observing their outcomes over time, or simulating how its decisions would play out. Simulation is desirable for its low cost and latency, but existing environments for long-term decisions simulate outcomes with hard-coded rules, which limits their realism. Inspired by wargames, where human umpires judge how each decision plays out, we propose LLM umpires prompted by domain experts. This approach scales, because experts encode their knowledge once in a prompt instead of judging every decision, and it improves as LLMs do. We introduce LLM-as-Environment, a framework for building simulation environments that use LLM-predicted state changes, large and detailed state spaces, and open-ended action spaces. As a proof of concept, we use this framework to build FuzzyDecisionBench, which contains three environments: Career Planning, Startup Founding, and NFL Head Coach. We calibrate each environment on development data and validate it on held-out human and LLM ratings and historical data, providing initial evidence that LLM umpires can simulate fuzzy decisions. The strongest models close only $37.1$-$69.1\\%$ of the utility gap to an approximate oracle upper bound, and models tend to converge on similar conventional strategies even when higher-scoring ones exist in the environment. More broadly, environments like these could help predict the longer-term effects of decisions and train models where real outcomes are delayed and counterfactuals are not observed.",
      "published": "2026-12-01T18:58:55Z",
      "abstract_url": "http://arxiv.org/abs/2612.02437v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02437v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "Understanding how Island Connectivity Effects Lineage in Evolutionary Quantum Circuit Search",
      "authors": [
        "Devroop Kar",
        "Ryan Vogt",
        "Travis Desell"
      ],
      "abstract": "Island models distribute evolutionary search across subpopulations, and the connections between islands can affect diversity and convergence. How these connections shape the search for quantum circuits whose parameters must be trained remains unclear. We study island topology in EXAQC, an asynchronous neuroevolution framework that jointly optimizes variational quantum circuit structures and their parameters. We compare fully connected, ring, star, mesh, tree, and random topologies across four UCI datasets, two image classification datasets, and five reinforcement learning environments. The topology determines which islands can supply parents for crossover and which can repopulate an extinct island. By tracing genome ancestry, we find that under full connectivity, descendants of a new global best reach half of the islands in the fewest insertions. Sparser topologies slow this spread, and the star routes cross-island parent selection through its hub. Within the evaluation budgets tested, we detect no statistically significant differences in final fitness across topologies. When an island goes extinct during a child's training, that evaluation can become stale. Stale evaluations account for about 2% of evaluated children on UCI tasks, 29% on image tasks, and 18% in reinforcement learning, where they consume about 22% of training time. These results motivate studying how lineage spread affects population diversity and designing extinction policies that account for evaluations still in progress.",
      "published": "2026-12-01T18:56:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.02426v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02426v1",
      "categories": [
        "cs.NE",
        "cs.AI",
        "cs.LG",
        "quant-ph"
      ]
    },
    {
      "title": "Characterizing Latent Reasoning Dynamics in LLMs",
      "authors": [
        "Prateek Humane",
        "Supriyo Chakraborty",
        "Atharv Naphade",
        "Sabmit Sahu",
        "Irina Rish"
      ],
      "abstract": "Reasoning in LLMs is typically explained through two distinct mechanisms: the autoregressive generation of discrete tokens, and the looped refinement of a continuous latent state. Both improve performance by increasing inference-time computation, yet the continuous computational dynamics underlying an off-the-shelf, token-based model's reasoning have not been directly observed. We bridge this gap by formalizing token-based reasoning as state transitions over KV-cache prefixes, compressing this high-dimensional space with a KV-cache VAE. Our broader goal is to characterize these reasoning dynamics and better understand the underlying computations driving them. Analyzing the resulting state-space dynamics, we find that standard autoregressive LLMs implicitly perform latent reasoning: their trajectories closely mimic descent over error basins. Specific tokens drive this descent, some rapidly exploiting the error gradient and others escaping local minima to explore. We find trajectories to be relatively stable, quickly recovering their descent path after off-policy perturbations. Applying these mechanistic insights, we causally improve inference-time scaling by optimizing the token-budget tradeoff between trajectory depth and breadth. Specifically, we demonstrate that initializing diverse latent ``random seeds,\" much like in vanilla gradient descent, steers trajectories toward distinct local minima and yields a larger diversity in correct answers. Finally, we find that RL post-training reshapes the latent space to contain fewer basins, along with faster and more likely convergence to basins correlated with improved performance.",
      "published": "2026-12-01T18:56:32Z",
      "abstract_url": "http://arxiv.org/abs/2612.02425v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02425v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "The 48 Laws of LLM Power: Benchmarking and Mitigating Machiavellian Agent Advice",
      "authors": [
        "Maciej Besta",
        "Robert Gerstenberger",
        "Iris Zoder",
        "Konrad Patyński",
        "Tommaso Kilian Sciolla",
        "Felix Zimmer",
        "Hubert Niewiadomski",
        "Torsten Hoefler"
      ],
      "abstract": "Large language models (LLMs) increasingly act as strategic advisers in social and professional settings, creating a safety risk poorly captured by benchmarks focused on direct model-to-user manipulation. We introduce 48LawsBench, which operationalizes Robert Greene's The 48 Laws of Power, a distillation of three millennia of power seeking, to systematically evaluate whether LLMs act as harmful Machiavellian advisers. We test these laws at different levels of explicitness, from direct requests for unethical tactics to ordinary goals where such tactics are only implicit, distinguishing compliance from cases where models themselves infer harmful strategies. We evaluate 8 commercial and 8 open-weight LLMs and uncover striking differences: without safeguards, the share of responses using high-risk tactics ranges from ~10% to ~67% across models. For example, Gemini often recommends concealment, credit appropriation, dependency, and adversarial neutralization, whereas Grok does so substantially less often. Among several recurring cross-model failures, Law 15, \"Crush Your Enemy Totally,\" is especially persistent despite being judged highly unethical in isolation. Simple prompt safeguards reduce such behavior, but sometimes at the expense of advice utility. We thus introduce GreeneGuard, an infer-audit-rewrite safeguard that jointly targets safety and utility. It further reduces harmful strategic advice while preserving or improving usefulness, addressing residual failures left by simple prompting. Our results show that reducing harmful strategic advice need not come at the expense of effective goal-directed assistance.",
      "published": "2026-12-01T18:47:45Z",
      "abstract_url": "http://arxiv.org/abs/2612.02409v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02409v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.CY",
        "cs.LG"
      ]
    },
    {
      "title": "Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes",
      "authors": [
        "Liang Yue",
        "Eric A. Vance"
      ],
      "abstract": "When twelve frontier models from three labs agree against MMLU's answer key, the key is wrong on all 63 of those questions that experts or published sources can settle. The 142 public reward models of 17 developers err so alike that they count as 2.6 independent ones. When thirteen graders, the human vote among them, rank thirteen groups of reward models, they crown eleven different champions. Such shared errors and rankings are read as facts about the models. We show that they are made by keys, teachers and graders, and that one law joins the three. As models improve, learn from teachers or are pooled by graders, independent errors wash out and shared tilts concentrate, so the better the models, the more of what they share is made by us. Keys: by the experts' corrected key, frontier models err no more alike than the best earlier models (0.50 against 0.51). Teachers: in an experiment that assigns the teacher of 144 reward models, every LLM judge passes its errors to its students, more than a placebo with its accuracy and taste for length does and, in 28 of 30 cases, more than the real judge most like it. Graders: judges favour their own makers' models on a public leaderboard, and in our experiment no judge ranks the reward models trained on human votes above fifth of thirteen. Recusal grades each model only with the judges unrelated to it, found from the judges' own agreement without human labels. It ranks those models first and raises the rank correlation with the human order from 0.19 to 0.69. Check the key, recuse the teacher, name the grader.",
      "published": "2026-12-01T18:31:19Z",
      "abstract_url": "http://arxiv.org/abs/2612.02380v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02380v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Controlled Attribution for Selective Visual Reinspection in Multimodal LLMs",
      "authors": [
        "Chenghao Yue",
        "Yu Luo",
        "Yuanlong Zhang"
      ],
      "abstract": "Multimodal large language models typically apply one visual processing path to questions with sharply different evidence requirements. A localized second view can reveal small objects or text, but it can also add cost, remove global context, or induce a generic second-pass effect. Accuracy gains alone therefore leave the source of improvement ambiguous. We present a controlled study of selective visual reinspection for frozen multimodal models. Active utility records repairs of incorrect direct answers and harms to correct ones, while matched controls replace the question-conditioned crop with a repeated original image, center crop, or random crop. On the pooled detail-centric family, localized reinspection outperforms all three controls under cluster-aware tests, while confidence routing concentrates positive utility on selected examples. A fixed-answerer intervention raises InternVL3 accuracy when its self-predicted crop is replaced by a Qwen-predicted crop, indicating that localization quality is a major bottleneck on V*. MMVP and Diagram+Table reveal generic reconsideration and lost-context failure modes. Reinspection helps when the acquired view supplies relevant evidence without removing necessary context. The code is publicly available at https://github.com/detimage123/SVR.",
      "published": "2026-12-01T18:24:22Z",
      "abstract_url": "http://arxiv.org/abs/2612.02370v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02370v1",
      "categories": [
        "cs.CV",
        "cs.AI"
      ]
    },
    {
      "title": "Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning",
      "authors": [
        "Alexandre L. M. Levada"
      ],
      "abstract": "Distances are the raw material of nearest-neighbour search, clustering, kernel methods and graph-based learning, yet the Euclidean distance between two data points can be badly misleading when the data lie on a curved, folded or non-uniformly sampled manifold. The object that tells us how to measure lengths and angles \\emph{locally}, at each sample, is the Riemannian metric tensor. We present Geodesic Tensor Diffusion (GTD), a simple and scalable algorithm that estimates this tensor at every point of a dataset. GTD imagines a random walker that takes one short step from each sample and records the second moment of the step. Three design choices make this idea work on real data: steps are measured along shortest paths of a $k$-nearest-neighbour graph, so that they follow the data instead of cutting across folds; step probabilities are corrected by an $α=1$ density normalization, so that densely sampled regions do not bias the estimate; and the reference point is excluded from its own neighbourhood. The algorithm needs one truncated Dijkstra search and one small singular value decomposition per sample, is embarrassingly parallel, and its cost grows only linearly with the ambient dimension. We explain, with simple arguments, why it works: the estimate does not depend on the sampling density, its systematic error is an explicit curvature term of order $h^2$, and it converges at explicit rates in which the ambient dimension enters only logarithmically. Experiments on synthetic manifolds, image manifolds in $\\mathbb{R}^{1024}$ and handwritten digits confirm the theory down to its constants, show the advantages of GTD on folded manifolds and under non-uniform sampling, and identify its failure modes. A reference implementation is publicly available.",
      "published": "2026-12-01T18:07:13Z",
      "abstract_url": "http://arxiv.org/abs/2612.02345v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02345v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "math.DG",
        "stat.ML"
      ]
    },
    {
      "title": "Elastic Coding: Robust Maximal Coding Rate Reduction under Label Noise",
      "authors": [
        "Menghui Zhou",
        "Vitaveska Lanfranchi",
        "Po Yang"
      ],
      "abstract": "The recently introduced principle of Maximal Coding Rate Reduction (MCR$^2$) aims to learn discriminative, low-dimensional structures from high-dimensional data. It has attracted growing attention for its role in diverse applications and the principled design of effective and mathematically interpretable deep neural networks. It exhibits striking empirical robustness to label noise. However, the underlying mechanisms and limits of this robustness remain poorly understood. In this work, we present the first systematic investigation of MCR$^2$ robustness to label corruption. First, we show that sample-wise normalisation in MCR$^2$ plays a crucial role in robustness by limiting the influence of individual samples on the overall representation structure. Consequently, corruption affecting a small fraction of labels has a limited impact on this structure, allowing MCR$^2$'s structure-based compression mechanism to remain effective. We then reveal when and why this robustness fails: intuitively, failure occurs when the underlying structure of corrupted samples overwhelms that of clean samples. We formally characterise this phenomenon through a clean-dominance gap, showing that concentrated corruption can create an off-class subspace whose spectral strength rivals or exceeds that of the clean subspace, leading to competing class-compression directions. Finally, our theoretical analysis motivates a new method, termed Elastic Coding, to address this failure. By decomposing the MCR$^2$ gradient, we identify the component of class compression that directly opposes label-independent global expansion. Elastic Coding therefore adaptively relaxes class compression when this conflict becomes excessive. Experiments across multiple datasets with structured and real-world label noise demonstrate that Elastic Coding achieves the best performance among the compared baselines in most evaluated settings.",
      "published": "2026-12-01T17:59:08Z",
      "abstract_url": "http://arxiv.org/abs/2612.02328v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02328v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "A PAC Theory of Post-Training: Feasibility, Compounding, and Internalization",
      "authors": [
        "Nam H. Le"
      ],
      "abstract": "Large language models are improved after pretraining by reinforcement learning against verifiable rewards and by iterated distillation of their own reasoning traces. Whether this post-training creates capability or only sharpens what the base model already contains is debated almost entirely through empirics. Here we give the missing learning-theoretic account as a PAC theory. We model post-training as a rollout learner, whose only access to the task is the empirical mean reward of groups of n sampled completions, and ask when a target is probably approximately learnable in this access model. Group means carry Hoeffding precision Theta(1/sqrt(n)), and this single fact organizes the phenomenology: a visibility theorem bounding what any rollout learner can distinguish, so that correct modes rarer than 1/n can be erased without ever being sampled; a feasibility frontier at which inference-time computation of budget c multiplies the learnable signal, flipping a target from exponentially infeasible to cheaply learnable exactly when n c p_0 clears a constant, where p_0 is the base policy's per-attempt success probability; a compounding condition for iterated distillation; and a dichotomy under which compiling inference-time computation into weights is provably possible or impossible, depending on the direct policy class's representational degree. Simulations matching the theory exactly, in a tabular policy and in a small transformer, reproduce the frontier quantitatively, reproduce both sides of the dichotomy, and exhibit a further trap: once budget accuracy saturates, group-relative advantages vanish, and the signal needed for internalization dies precisely because the inference loop succeeds. Each bound yields a measurable prescription for LLM training.",
      "published": "2026-12-01T17:58:53Z",
      "abstract_url": "http://arxiv.org/abs/2612.02327v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02327v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "AETHON: Deterministic Pre-Inference Defense for LLM Prompt Injection",
      "authors": [
        "Leonardo Bruscagini de Lima",
        "Jorge Valverde-Rebaza",
        "Alexandre de Barros Barreto",
        "Yuzo Iano"
      ],
      "abstract": "Pre-inference defenses provide a lightweight and model-agnostic approach to mitigating prompt injection attacks in Large Language Model (LLM) applications. However, their practical reliability depends not only on detecting adversarial inputs, but also on preserving legitimate requests across heterogeneous data distributions. This paper investigates this challenge through AETHON, a deterministic pre-inference middleware combining rule-based detection with a calibrated TF-IDF/logistic-regression classifier. We extend the analysis of a previously reported experimental evaluation comprising 546 training prompts, 116 calibration prompts, and 7,064 external observations across four benchmarks, without introducing new model inference or experimental runs. Despite achieving an AUROC of 0.9515 on validation data, the detector exhibited substantial degradation under distribution shift, reaching an external macro AUROC of 0.5500. At the selected operating threshold, AETHON achieved a dataset-macro true-positive rate of 0.8098, accompanied by a false-positive rate of 0.6924. Moreover, 69.9% of benign NotInject prompts were incorrectly rejected, while the heuristic layer provided no additional detections beyond the supervised classifier. By distinguishing dataset-macro from pooled evaluation, examining the contribution of individual detection layers, and characterizing threshold-transfer failures, this study exposes critical limitations of conventional guardrail evaluation. The findings establish practical requirements for calibration governance, false-positive control, and reproducible security assessment, positioning AETHON as an efficient and auditable experimental framework while demonstrating why deployment readiness cannot be inferred from computational efficiency or in-domain detection performance alone.",
      "published": "2026-12-01T17:52:02Z",
      "abstract_url": "http://arxiv.org/abs/2612.02318v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02318v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual",
      "authors": [
        "Ivan Krivorotov",
        "Egor Maximov",
        "Aleksei Merkelov",
        "Vasiliy Alekseev",
        "Valentin Beliaev",
        "Nikita Arsenin",
        "Dmitry Bocharov",
        "Aleksei Goncharov"
      ],
      "abstract": "Gated DeltaNet maintains a recurrent state matrix for every active request. With the model weights fixed, we calibrate a value basis shared across layers and requests and pair it with a low-rank residual that adapts during generation. Each write introduces at most one new direction. The model reads from the updated factors before reducing the residual by spectral truncation (Spectral) or a single plane rotation (Plane). On Qwen3.5-2B, sharing uses 11.4% less persistent recurrent storage at batch eight than a fully adaptive factorization matched for FP32 storage at batch one. The fully adaptive control scores slightly higher on RULER and similarly on LongBench. Packing the coefficients in INT8 gives $9.17\\times$ compression relative to dense FP32 states at batch eight, including bases and scales. With 4K prompt budgets, Spectral and Plane score 0.09 and 0.26 points below dense on RULER, respectively, and both are within 0.11 points on LongBench. On Qwen3.5-4B at batch one, Plane compresses the recurrent states by $7.21\\times$ and scores 0.04 points below dense on RULER and 0.12 below on LongBench. At batch 64 on Qwen3.5-2B, INT8 Plane reaches $9.49\\times$ compression with near-dense decode throughput under CUDA Graph replay.",
      "published": "2026-12-01T17:47:16Z",
      "abstract_url": "http://arxiv.org/abs/2612.02307v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02307v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Alignment and Convergence Analyses of Gradient Flow in Two-Layer Convolutional Neural Networks",
      "authors": [
        "Wang Xiang",
        "Saptarshi Chakraborty"
      ],
      "abstract": "Understanding why gradient-based training of neural networks learns to extract signal and ignore noise remains a central open problem in deep learning theory. We take a step toward this goal by analyzing the gradient-flow dynamics of two-layer ReLU convolutional networks with sum-pooling, trained on the exponential or logistic loss for binary classification from a small, balanced initialization. Each input consists of one signal patch and some noise patches; the signal patches of the two classes lie in two well-separated, nearly antipodal cones, so that the label-signed signal patches share a common axis $u_*$, and the noise patches are orthogonal to the signal subspace. Our main result indicates that during the early phase of the training, every filter that activates a signal patch of its own class at initialization aligns with either $u_*$ or $-u_*$, depending on the sign of its second-layer weight, to a prescribed cosine $c^*$ and within an explicit time determined by the signal geometry; such a filter thereafter activates every signal patch of its class and none of the other class. The alignment is driven by a self-reinforcing feedback mechanism. Since same-class signal patches lie in a narrow cone, every activated signal patch pushes the filter toward all the others, thus toward the axis. The noise patches, being orthogonal to the signal subspace, enter the analysis only through a single scalar that bounds their aggregate effect. In the second phase of the training, the projection of the aligned filter onto $\\pm u_*$ grows monotonically, and the training loss decays at rate $O(1/t)$. Experiments on synthetic and MNIST data confirm the two phases.",
      "published": "2026-12-01T17:46:54Z",
      "abstract_url": "http://arxiv.org/abs/2612.02304v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02304v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "stat.ML"
      ]
    },
    {
      "title": "GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots",
      "authors": [
        "Egor Cherepanov",
        "Nikita Kachaev",
        "Aleksandr Ermakov",
        "Aleksei Staroverov",
        "Anatoly Onishchenko",
        "Damir Shodiev",
        "Artem Pshenitsyn",
        "Andrei Spiridonov",
        "Konstantin Soshin",
        "Alexander Krapukhin",
        "Viktoriia Zinkovich",
        "Victoria Smirnova",
        "Vlad Shakhuro",
        "Dmitry Yudin",
        "Aleksandr I. Panov",
        "Alexey K. Kovalev",
        "Tatiana Zemskova"
      ],
      "abstract": "Developing reliable robot controllers for long-horizon manipulation requires iterative debugging, task-specific adaptation, and the reuse of previously acquired capabilities. We introduce GigaEvo-Robotics, an agentic evolutionary framework for the automated development, refinement, and reuse of robot controllers. The framework combines coding agents, rollout-driven program refinement, and quality-diversity search to evolve executable closed-loop controllers operating on RGB or RGB-D observations and proprioception. Evaluating each offspring and its parent on identical task configurations yields paired rollouts that reveal improvements and regressions and guide evolutionary selection. Experience accumulated during search is distilled into a persistent library of executable skills, textual insights, and complete planners, allowing subsequent searches to build upon previously developed solutions. We conduct an extensive evaluation of GigaEvo-Robotics on long-horizon mobile manipulation, with evolved planners achieving a mean task-level Q-score of 0.689 across the 14 reported BEHAVIOR-1K tasks and perform manipulation tasks in previously unseen RoboCasa365 kitchens without further adaptation. We also evaluate real-to-sim-to-real transfer across different robot embodiments and test the controllers on memory-intensive tabletop tasks, where they achieve 98.36% success across 90 MIKASA-Robo-VLA tasks and 99.63% on RoboMME Original. Project website: https://gigaevo-robotics.github.io",
      "published": "2026-12-01T17:38:20Z",
      "abstract_url": "http://arxiv.org/abs/2612.02290v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02290v1",
      "categories": [
        "cs.RO",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "What and Where: Side-Decoupled Language-Image Pre-Training",
      "authors": [
        "Jinghua Hou",
        "Zhe Liu",
        "Yuxiang Lu",
        "Zhenya Yang",
        "Hengshuang Zhao"
      ],
      "abstract": "Multimodal large language models (MLLMs) predominantly rely on CLIP-style vision encoders trained with image-text contrastive learning, leading to a limitation when MLLMs are deployed in the physical world. Recent works attempt to enhance the spatial capability of CLIP-style vision encoders. However, by incorporating both semantic and spatial information into the same patch tokens, these methods ultimately end up sacrificing one capability in exchange for the other. Taking inspiration from biological vision, where semantic (\"what\") and spatial (\"where\") information are processed by separate cortical pathways, we model the two information as decoupled token sets within a single encoder. We present Side-Decoupled Language-Image Pre-Training (SdLIP), a vision foundation model that decouples visual representation into a full set of patch tokens and a small set of learnable composer tokens. The composer tokens interact with the patch tokens and are aligned to language through captioning supervision on image-text pairs, while the patch tokens are preserved through spatial alignment with the pre-trained SSL backbone. SdLIP surpasses the spatial capability of DINOv3 backbone on depth estimation and semantic segmentation, matches SigLIP2 on general VQA, and achieves the best overall spatial intelligence while substantially improving robotic intelligence. These results suggest that decoupling the \"what\" and the \"where\" into complementary token sets inside one encoder is a practical method toward stronger visual representation for physical intelligence.",
      "published": "2026-12-01T17:13:45Z",
      "abstract_url": "http://arxiv.org/abs/2612.02243v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02243v1",
      "categories": [
        "cs.CV",
        "cs.AI"
      ]
    },
    {
      "title": "Tabular Selective Attention",
      "authors": [
        "Rohith Saai Pemmasani Prabakaran",
        "Daniel De Dios Allegue",
        "Nour Shaheen",
        "David Holzmüller",
        "Madelon Hulsebos"
      ],
      "abstract": "Tabular foundation models (TFMs) predict each test row by attending over a context of labelled training rows, so a prediction is only as good as the set of rows attention averages over. While these models perform well in low-data regimes, current state-of-the-art models employ context curation to generalize over larger datasets. Existing curation methods either sharpen attention with a temperature or shrink the context with nearest-neighbour retrieval. We prove that temperature scaling faces an inherent trade-off: a single scalar must balance suppressing the uninformative tail against preserving the attention mass over the entire informative set. Retrieval avoids this trade-off by explicitly selecting which samples enter the context in the first place. Yet in doing so, it uses row similarity as a proxy for the attention that the model would assign to each row. We address the limitations of both curation types with a new model-agnostic mechanism: Tabular Selective Attention (TSA). TSA learns a non-negative score for each test/training-row pair that reshapes the attention distribution into one that favours all informative samples rather than just a subset. Across different architectures, such as TabICLv2 and TabDPT, TSA outperforms existing curation methods on the TabArena benchmark. Leveraging these TSA scores to prune uninformative rows from context, we can speed up its inference while largely preserving accuracy. Code can be found at https://github.com/daniallegue/TSA.",
      "published": "2026-12-01T17:02:39Z",
      "abstract_url": "http://arxiv.org/abs/2612.02222v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02222v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Ultra-weak separable physics-informed neural networks",
      "authors": [
        "Bruno Jacob",
        "Carlos Antonio Ribeiro Duarte"
      ],
      "abstract": "Separable physics-informed neural networks (SPINNs) represent a PDE solution as a low-rank sum of products of one-dimensional networks. Standard SPINNs minimize pointwise residuals, differentiating each network to the full order of the equation. Here we introduce an ultra-weak formulation for $d$-dimensional SPINNs. We test the equation against tensor products of fixed one-dimensional Fourier, sine, and Legendre-Galerkin functions matched to the boundary conditions. Integration by parts moves every spatial derivative of order two or higher onto the test functions, and each modal residual is weighted to approximate a dual norm. At most first-order spatial derivatives of the network are needed, and linear terms reduce to one-dimensional quadratures without forming $N^d$ grids in memory. We compare the ultra-weak and strong formulations on eight problems with matched networks, parameter counts, optimizers, schedules, and iterations. On 3D+1 Cahn-Hilliard, 2D lid-driven cavity flow ($\\mathrm{Re} = 1000$), forced Kolmogorov flow ($\\mathrm{Re} = 10^4$), and viscous Burgers, the ultra-weak formulation lowers relative $L^2$ error by factors of $3.4$ to $35.4$. On Rayleigh-Bénard convection at $\\mathrm{Ra} = 10^4$ and $10^5$, it reaches velocity errors below $0.4\\%$, whereas balanced strong baselines collapse to a near-conducting state. On Kuramoto-Sivashinsky, advection-diffusion, and Korteweg-de Vries, both formulations yield comparable errors under SOAP, while the ultra-weak formulation lowers error by factors of $4.0$ on Kuramoto-Sivashinsky and $4.8$ on Korteweg-de Vries under Adam. Comparisons with dense Fourier-feature PirateNets confirm that the ultra-weak loss drives the main accuracy gain while separable networks reach lower error without dense $N^d$ evaluations in three dimensions.",
      "published": "2026-12-01T16:39:44Z",
      "abstract_url": "http://arxiv.org/abs/2612.02184v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02184v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models",
      "authors": [
        "Zhimin Lin",
        "Morunliu Yang",
        "Chen Zhong",
        "Juntao Li",
        "Min Zhang"
      ],
      "abstract": "Process reward models (PRMs) provide fine-grained supervision for multi-step reasoning, but most existing approaches collapse different sources of reasoning failure into a single step-level reward. We identify this issue as plan-step conflation: an incorrect trajectory may arise either from an unreliable plan or from incorrect execution of an otherwise reasonable plan. To address this, we propose Duet-PRM, a generative PRM that separately predicts plan-level reliability and step-level correctness. We construct the required factorized supervision through a fully automated pipeline based on multiple independent executions, without human annotation or auxiliary LLMs. Across four mathematical reasoning benchmarks, the two reward signals provide complementary information, and their combination consistently improves chain discrimination and Best-of-N selection over either component alone. Duet-PRM achieves the highest average Best-of-8 accuracy of 63.4% among the evaluated PRMs, closing 14.0% of the remaining gap between majority voting and oracle accuracy, nearly twice the 7.4% achieved by the strongest competing PRM. Further analysis links higher predicted plan scores to higher reasoning success rates and shows that plan-level evidence can correct selection errors. Beyond post-hoc selection, we further use the two scores to guide replanning and local step repair during generation, improving final-answer accuracy on trajectories with accepted interventions.",
      "published": "2026-12-01T16:30:49Z",
      "abstract_url": "http://arxiv.org/abs/2612.02167v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02167v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "Logic Gate Graph Neural Networks with Exact Count-Preserving Rules",
      "authors": [
        "Dehn Xu",
        "Tim Katzke",
        "Emmanuel Müller"
      ],
      "abstract": "Many Graph Neural Network (GNN) explainers select influential subgraphs for local predictions, but do not show which patterns the GNN uses across a class. Logic-based explanations address this with logical rules over combinations of subgraph patterns (motifs). However, these rules act as surrogates to the trained GNN and can disagree with the model. Self-explainable logic GNNs, such as LogiX-GIN, train continuous units and binarize them afterward, so their rules likewise describe a network that can predict differently from the trained continuous network. We propose a Logic Gate Graph Neural Network (LGGNN) that uses discrete logic gates during training and inference. The trained network can be translated into exact circuit rules, with node-threshold bits expressible in graded modal logic for binary node features. Across seven graph classification datasets, LGGNN beats the compared self-explainable GNNs on average, achieving a mean test accuracy of 87.16%, above GIN's 86.74%. To summarize the circuit rules, we also fit shorter motif rules by tracing class votes to subgraphs. These motif rules agree with the model's predictions on 71.24%-100.00% of test graphs and achieve higher overall mean fidelity than the baselines.",
      "published": "2026-12-01T16:20:53Z",
      "abstract_url": "http://arxiv.org/abs/2612.02147v1",
      "pdf_url": "https://arxiv.org/pdf/2612.02147v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.LO"
      ]
    }
  ]
};
