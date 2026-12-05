const PAPERS_DATA = {
  "last_updated": "2026-12-05 07:16:17 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Introspective Features for Failure Prediction in Vision-Language-Action Models",
      "authors": [
        "Ziyao Shangguan",
        "Ann Song",
        "Tesca Fitzgerald"
      ],
      "abstract": "Existing approaches for failure prediction in vision-language-action models (VLAs) rely on information derived from policy inputs, outputs, and latent representations. However, the predictive value of relationships among internal signals, such as attention weights, value vectors, and hidden states, and their evolution during execution remains underexplored. We hypothesize that these patterns can support early and accurate prediction of a VLA's eventual failure. To capture these patterns, we introduce WAIT features, a set of hypothesis-driven introspective features organized around four categories: World Sensitivity, Attention-Attribution Agreement, Internal Coordination, and Temporal Consistency. We then learn temporal patterns over these features using episode-level outcome labels. Across three policy families and two LIBERO-based task settings, our models predict failures earlier and more accurately than existing methods and generalize to unseen tasks.",
      "published": "2026-12-03T18:59:09Z",
      "abstract_url": "http://arxiv.org/abs/2612.06308v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06308v1",
      "categories": [
        "cs.RO",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Self-Reinforcing Creativity in Diffusion Generative Models",
      "authors": [
        "Maya Vishnevsky",
        "Shelly Golan",
        "Guy Ohayon",
        "Daniel Cohen-Or",
        "Or Patashnik"
      ],
      "abstract": "Creativity is commonly understood as the production of content that is both novel and meaningful. While existing diffusion models can synthesize images that appear to generalize beyond the training data, their creative capacity remains limited. In this paper, we present a method for fine-tuning a diffusion model to generate highly creative image samples that extend beyond its initial output distribution. This is achieved by rewarding the model for generating images that are perceptually distant from its original outputs, using a distance function derived from the model itself. At the same time, we keep its distribution close to the pre-trained one through a KL penalty. Despite using no external supervision or reward functions, our model preserves the pre-trained model's image quality while producing highly novel samples. We further show that existing reinforcement-learning methods for diffusion-model post-training can fine-tune such models directly, as they optimize KL-regularized reward objectives of the same form. These off-the-shelf methods can therefore use the model's own novelty signal to amplify its creative capacity, making the process self-reinforcing. We demonstrate our method across settings ranging from a simple two-dimensional distribution and unconditional MNIST generation to a large-scale text-to-image model. Across these domains, the fine-tuned models produce outputs that depart from the typical generations of their pretrained counterparts while preserving coherent structure. The resulting models generate such outputs through standard sampling, eliminating the need for per-sample optimization or specialized inference-time steering.",
      "published": "2026-12-03T18:58:47Z",
      "abstract_url": "http://arxiv.org/abs/2612.06302v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06302v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.GR",
        "cs.LG"
      ]
    },
    {
      "title": "Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs",
      "authors": [
        "Mohit Singh Chauhan",
        "Dylan Bouchard"
      ],
      "abstract": "Uncertainty quantification (UQ) methods detect hallucinations by assigning each LLM response a confidence score based on its token probabilities, self-consistency among sampled responses, or the model's self-assessment. Regulation increasingly requires watermarking of LLM-generated text, which changes how the model selects tokens and thereby alters the signals that UQ methods rely on. We evaluate UQ on watermarked LLMs and find that its performance can drop considerably when confidence scores are computed from watermarked token probabilities or from repeated generations that share the same watermark key, two settings that users of commercial APIs may face. Under SynthID and GumbelSoft, mean AUROC over models and datasets decreases by 0.05--0.09 for token-probability-based scorers and by 0.10--0.15 for self-consistency scorers. To recover the performance of self-consistency scorers, the conventional approach when token probabilities are unavailable, we propose \\emph{echoed-salt generation}, a black-box method that prompts the model to begin each sampled response with a distinct random string and discards the string before scoring. Across four watermarking schemes, five open-weight LLMs and four short-form datasets, echoed-salt generation restores the AUROC of self-consistency scorers to within 0.01 of standard sampling without a watermark and recovers most of the lost AUROC on two commercial LLMs.",
      "published": "2026-12-03T18:39:41Z",
      "abstract_url": "http://arxiv.org/abs/2612.06243v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06243v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "GLANCE: Global-Local Alignment of Neural and Contextual Embeddings for Brain-Language Sentence Retrieval",
      "authors": [
        "Mehrnaz Asadi",
        "Parsa Razmara",
        "Saba A. Farahani",
        "S. Alireza Seyyed Mousavi",
        "Hung Cao",
        "Amir M. Rahmani",
        "Terence D. Sanger"
      ],
      "abstract": "Identifying heard language from neural activity requires models that align distributed, time-varying brain signals with linguistic representations. We introduce GLANCE (Global-Local Alignment of Neural and Contextual Embeddings), a framework for sentence retrieval from stereo-electroencephalography (sEEG) recorded during naturalistic movie viewing. GLANCE combines recurrent temporal encoding and spatial attention with complementary global and local matching pathways. The global pathway aligns a neural sentence representation with candidate sentence embeddings, while the local pathway compares time-resolved neural features with contextual candidate-word embeddings, without requiring word-onset supervision or a fixed word-to-time alignment. Training combines a multi-positive contrastive objective that accounts for repeated transcripts, lightweight adaptation of frozen text features, and paired full and partially masked neural views. We evaluate GLANCE on 13 recordings from four Brain Treebank participants using temporally blocked splits. Under 100-way within-movie retrieval, GLANCE achieves subject-averaged Recall@10 of 15.13% with standard candidates and 14.20% with duration-matched candidates. Mean Recall@10 exceeds the 10% random-ranking reference in all 13 recordings under both protocols. These findings support global-local embedding alignment for retrieving heard sentences from intracranial activity during naturalistic movie viewing.",
      "published": "2026-12-03T18:30:10Z",
      "abstract_url": "http://arxiv.org/abs/2612.06225v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06225v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning",
      "authors": [
        "Andy Zeyi Liu",
        "Haoran Sun",
        "Yagiz Devre",
        "Lukas Kuhn",
        "Michael Li",
        "Lucas Maes",
        "Lucas Baker",
        "Randall Balestriero",
        "John Sous"
      ],
      "abstract": "The Joint-Embedding Predictive Architecture (JEPA) is a new paradigm of machine learning that learns and predicts in representation space rather than input space, and has thus received wide interest due to its promise in vision and robotics. However, until now, there has been no systematic study of how JEPA pretraining scales. In this work, we study a video JEPA model, LeVJEPA, and derive its scaling laws for encoders of 5.5M--1.01B parameters pretrained on approximately 170,000 hours of video data. We establish an empirical scaling law for training to convergence, a protocol that reflects the current practice of training for more than one pass over data mixtures due to the limited amount of available data. We show that the test loss correlates strongly with downstream performance on tasks across image recognition, video understanding, and robotic manipulation as a function of scale, indicating that the reduction in test loss predicted by our scaling law translates into improved capabilities. We further study the limit of fresh data by fitting a scaling law over one nominal pass, composed mostly of fresh data, and make contact with scaling laws found in the prior literature. Both scaling laws show that LeVJEPA is data efficient, more so on fresh data, and that its compute-optimal allocation assigns a larger share of additional compute to model size than to data. On fresh data, the compute-optimal data size grows nearly as the square root of the model size, suggesting that training on fresh data at larger scales may be possible with aggressive scaling of model parameters, which becomes more useful as fresh data become harder to obtain.",
      "published": "2026-12-03T18:29:31Z",
      "abstract_url": "http://arxiv.org/abs/2612.06223v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06223v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CV",
        "stat.ML"
      ]
    },
    {
      "title": "On the use and limitations of large language models in historical scholarship",
      "authors": [
        "Holle Meding",
        "Aurel Daugs"
      ],
      "abstract": "The integration of LLMs into historical research raises methodological and epistemological challenges. This analysis addresses five key issues: (1) hallucinations, (2) chrono-insensitivity, (3) informational presentism and Anglocentrism, (4) human alignment and content moderation, and (5) opacity. Against this backdrop, we demonstrate the potential of LLMs for Named Entity Recognition (NER) through a case study of GDR memory discourse and advocate a critical, use-specific engagement with LLMs.",
      "published": "2026-12-03T18:24:04Z",
      "abstract_url": "http://arxiv.org/abs/2612.06215v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06215v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "MedLean: A Modest Step Toward Reviving Formal Medical Verification as a Safety World Model in the Era of MLLMs",
      "authors": [
        "Zhihao Tang",
        "Chao Li",
        "Jun Zhao"
      ],
      "abstract": "Formal medical verification encodes clinical guidelines into mathematical logic to audit care plans, yet traditional tools stalled under heavy coding burdens, manual record extraction, and opaque outputs. Conversely, multimodal and large language models (MLLMs and LLMs) excel at clinical text processing but still release contraindicated therapies under missing tests and omit mandatory clinical duties. We investigate whether formal medical verification can be revived alongside MLLMs as their interactive safety world model. Focusing on oncology, we introduce MedLean, a two-stage Lean 4 framework comprising an offline compiler and Z3 full-space auditor (MedLean-Compiler) over four NCCN and CSCO guidelines (1,861 executable rules) and an online verification kernel proved across 23 machine-checked theorems (MedLean-Verifier). Static auditing uncovers 362 binary negative-default leaks alongside genuine published-guideline contradictions. Across 428 multi-cancer cases with DeepSeek-V4.1-Flash and GPT-6.2-Astra, MedLean drives high-risk releases to 0% and lifts whole-plan certification to 98.4% and 100%. Binary rule engines actively degrade mandatory-duty completion below unverified LLMs, and safety-first models achieve full base certification partly through conservative omission unless paired with consultation-target accountability.",
      "published": "2026-12-03T17:44:48Z",
      "abstract_url": "http://arxiv.org/abs/2612.06157v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06157v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "StageGate-RSI: Stage-Decoupled Attribution and Statistically Gated Recursive Self-Improvement for Agentic Vulnerability Discovery",
      "authors": [
        "Jingyang Lu",
        "Jingwei Zhang",
        "Jialin Yu",
        "Ting Liu",
        "Huang Xia",
        "Ke Huang",
        "Paul Zhou",
        "Shawn Yang",
        "Yang Chen",
        "Huayi Li",
        "Yulong Zhang",
        "Zhixian Yan"
      ],
      "abstract": "Autonomous vulnerability discovery agents powered by large language models (LLMs) hold promise for auditing production codebases, yet enabling them to recursively self-improve (RSI) from their own execution trajectories faces three obstacles: (i) historical benchmark contamination that leaks ground-truth labels or inverts pre/post-fix polarity; (ii) a post-fix specificity collapse, where end-to-end agents achieve high pre-fix recall (74.84%-76.96%) but near-random post-fix specificity (39.22%-43.12%); and (iii) high-variance stochastic optimization, where a 14%-15% per-sample trajectory flip rate causes naive reflective evolution to overfit validation noise or trade recall for specificity. We introduce StageGate-RSI, a framework for evaluating and recursively self-improving such agents. First, we construct two zero-leakage paired benchmarks (PairVuln-Multi, 203 commit pairs; PairVuln-Single, 1,241 commit pairs) via a five-stage automated curation pipeline. Second, we decouple Stage-1 hypothesis generation from Stage-2 agentic verification using Teacher-Forced Hypothesis Cards. Third, we design a seven-slot RSI outer loop featuring four-quadrant contrastive pair reflection and a pre-registered multi-gate statistical defense protocol. Stage-decoupled attribution reveals that 56.9% of end-to-end post-fix false positives on PairVuln-Single stem from Stage-1 post-fix topic shift; pre-fix hypothesis forcing lifts post-fix specificity by 32.36 percentage points to 75.48% and paired accuracy by 14.25 points to 73.23%. Under location-only cards, about 70% of Stage-2 post-fix false alarms pivot to unrelated secondary code smells. Finally, our gated RSI outer loop neutralizes the Winner's Curse and threshold shifts, achieving a confirmed 2.26 percentage point search gain and a 1.83 point held-out validation gain (6.67 points specificity) via section-bounded base rubric evolution.",
      "published": "2026-12-03T17:36:07Z",
      "abstract_url": "http://arxiv.org/abs/2612.06134v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06134v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "HealthOpsBench: Administrative Work in Outpatient Neurology",
      "authors": [
        "Umang Malik",
        "Sohil Bhagat",
        "Mayank Kumar",
        "Shuvi Shrivastava",
        "Suhana Bedi",
        "Aditya Narayan"
      ],
      "abstract": "Agent benchmarks in healthcare have focused largely on clinical work, yet much of what lets a practice treat and bill its patients is administrative. We introduce HealthOpsBench, 40 administrative tasks from US outpatient neurology built from de-identified records of real practices: 6 prior authorizations by fax, 13 by payer portal, 12 claim decisions and 9 referral intakes. To finish a task, an agent must find and reconcile evidence across visit notes, administrative notes, scanned documents and billing history, then deliver the output the next person needs, such as a payer form ready for submission or a justified decision to file or hold a claim. Agents work through a file system, a FHIR-compatible server, and a simulated EHR and payer portal that they operate by computer use. Six frontier models each made three attempts on every task. Gemini 4 Neon had the highest combined completion rate (46.7%), followed by Claude Opus 5.5 (42.1%), but no model led everywhere: Neon was strongest at finding the evidence that matters, Opus at resolving conflicting records and GPT-6.2 Astra on the tasks that require computer use. In an ablation that replaces the EHR screens with API access to the same charts, the models weakest at computer use improved the most, but other failures remained and the best completion rate on these tasks reached 56%.",
      "published": "2026-12-03T17:03:40Z",
      "abstract_url": "http://arxiv.org/abs/2612.06078v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06078v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "Diffusion Adaptation Under Distribution Shifts via Distributionally Robust Optimization",
      "authors": [
        "Zifan Wang",
        "Amir Mohammad Karimi Mamaghan",
        "Riccardo De Santi",
        "Ya-Ping Hsieh",
        "Stefan Bauer",
        "Michael M. Zavlanos",
        "Andreas Krause",
        "Karl H. Johansson"
      ],
      "abstract": "Fine-tuning pretrained diffusion models to optimize downstream utilities is central to their real-world deployment. Existing fine-tuning methods typically optimize average performance under the training distribution but can be vulnerable to test-time distribution shifts. We study shifts in group proportions, such as changes in the relative frequencies of text-prompt categories or protein-backbone classes. To address these shifts, we propose Group Distributionally Robust Generative Optimization (GDRGO), which maximizes worst-case expected reward over a prescribed uncertainty set of group mixtures. Unlike prior approaches that alternate between group-weight estimation and model update, we derive an exact reformulation that decomposes GDRGO into a lightweight group-weight optimization followed by a single fine-tuning run with a specific reward. This decomposition allows to bypass repeated model evaluation to update adversarial group weights during fine-tuning, substantially improving computational efficiency. Experiments on 2D illustrative settings, text-to-image generation with continuous diffusion models, and protein inverse folding with discrete diffusion models demonstrate the practical effectiveness of GDRGO.",
      "published": "2026-12-03T16:51:35Z",
      "abstract_url": "http://arxiv.org/abs/2612.06059v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06059v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs",
      "authors": [
        "Harel Mendelman",
        "Shaked Brody",
        "Roi Ronen",
        "Tsachi Blau",
        "Niv Nayman",
        "Shai Mazor",
        "Ronen Talmon",
        "Shahar Tsiper",
        "Alona Golts"
      ],
      "abstract": "Masked Diffusion LLMs can accelerate language generation through parallel decoding, but unmasking incompatible token combinations can degrade quality. Recent attention-based dependency-aware samplers construct a graph where the masked positions are nodes and the edges correspond to direct attention map weights. Though achieving impressive acceleration, these consider only direct or single-hop relations in the graph, disregarding multi-hop connectivity. We introduce GRID -- Graph Resistance Independent Decoding -- a training-free sampler that replaces the direct-edge coupling score with effective resistance, a parameter-free connectivity measure that aggregates both direct and indirect routes between masked positions. To analyze how samplers perform on complex multi-hop graph structures, we introduce Dep-Bench, a controlled benchmark with five datasets spanning four graph structures and known dependencies at varying depths. On Dep-Bench, GRID's advantage over direct-edge methods grows consistently with depth. On ParallelBench, a public benchmark focused on parallel decoding, GRID achieves up to 2x decoding-step speedup over the fastest competing sampler, for a given quality threshold of 95% of the category-level top-1 score. Finally, across 16 leading model and LLM reasoning benchmark combinations, GRID achieves 3-10x speedup over top-1 decoding and 7-11% improvement over the fastest competing sampler, at comparable accuracy. The combined results validate that multi-hop connectivity is a valuable and underutilized signal for dependency-aware parallel decoding.",
      "published": "2026-12-03T16:36:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.06029v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06029v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "stat.ML"
      ]
    },
    {
      "title": "A Pareto Front of Control Targets for the Learning Dynamics of Recurrent Neural Networks",
      "authors": [
        "Lorenzo Livi",
        "Filippo Maria Bianchi"
      ],
      "abstract": "Controlling the learning dynamics of recurrent neural networks requires knowing which dynamical regimes to target and how to preserve them while the task is learned. We develop a theoretical framework that turns the selection of such targets into a multi-objective optimization problem with an explicit Pareto front. The front balances temporal reach---how far into the past dependencies can be learned with a given sample budget---against the stability of the modeled time-scale spectrum, while requiring sufficient responsiveness to the available controls. The construction rests on a reach--sensitivity trade-off: under stated late-training assumptions, broadening the spectrum of effective time scales extends temporal reach but weakens control responsiveness and increases the sensitivity of the modeled spectrum. The front quantifies how much stability must be surrendered for a desired increase in temporal reach. Requirements on reach and stability select a target regime; a second stage chooses its most responsive available realization. Experiments on trained gated recurrent networks support the predicted trade-off and demonstrate that selected regimes can be acquired through feedback and maintained while task learning continues. Under the same control budget, balancing these demands significantly improves timely acquisition and maintenance compared with choosing regimes solely to maximize the sensitivity of the modeled spectrum. These results establish dynamical regimes as explicit control targets and provide a foundation for developing reliable and controllable learning with formal guarantees.",
      "published": "2026-12-03T16:33:29Z",
      "abstract_url": "http://arxiv.org/abs/2612.06026v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06026v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "physics.data-an"
      ]
    },
    {
      "title": "CADAgentBench: Benchmarking LLM Agents on End-to-End Mechanical Engineering Workflows",
      "authors": [
        "Jiale Liu",
        "Guanguan Ke",
        "Shaokun Zhang",
        "Xinchen Zhang",
        "Huazheng Wang",
        "Qingyun Wu"
      ],
      "abstract": "Large language model (LLM) agents show strong promise for automating mechanical part development, from reading drawings and standards to computer-aided design and physics simulation. However, existing benchmarks remain fragmented, mostly testing single-turn shape generation without structural physics or relying on model-based judges. We introduce CADAgentBench, an agentic benchmark for end-to-end mechanical engineering workflows across closed-ended reconstruction and open-ended structural design optimization. Each task provides an interactive sandbox with 3D rendering and an in-loop solver, while an isolated rule-based verifier grades true-scale geometry and unseen load checks. We ground 200 public tasks in real industrial parts and published standards, perturbing dimensions to limit reliance on prior knowledge and verifying task solvability. We benchmark 11 frontier LLM agents, finding that the strongest achieves 75.0% overall and different model families lead two different tracks. Trajectory analysis further reveals that dense drawings remain hard despite 3D rendering, whereas design agents overfit in-loop checks and fail the final judge. These findings provide practical guidance for the broader research community.",
      "published": "2026-12-03T16:26:33Z",
      "abstract_url": "http://arxiv.org/abs/2612.06015v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06015v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably",
      "authors": [
        "Wenhao Lu",
        "Josua Spisak",
        "Jae Hee Lee",
        "Stefan Wermter"
      ],
      "abstract": "Reinforcement learning from verifiable rewards (RLVR) can substantially improve the task performance of language and vision-language agents. Yet outcome gains do not reveal the quality of an agent's visible reasoning. In interactive settings, this concern extends across turns as observations and action outcomes accumulate, making it important to assess how reliably an agent maintains a running account of the ongoing interaction, especially when its traces are used for human understanding or auditor oversight. To address this need, we systematically evaluate reasoning traces from interactive agents throughout RLVR, with reasoning trace reliability as a multidimensional target operationalized by three rubrics: grounding in the current observation, coherence between reasoning and the selected action, and temporal consistency with interaction history. Empirical results show that task performance and trace reliability may improve together across training, yet within a fixed checkpoint, traces from higher-performing trajectories are often not materially more reliable. Reliability also tends to decline toward later interaction turns, even in trajectories that ultimately succeed. Qualitative trace audits further show that agents often carry stale or unsupported task-state beliefs into later-turn reasoning after failed actions. Together, these analyses clarify the limits of RLVR in producing reasoning that remains reliable throughout an interaction, even when it appears plausible, and identify where multi-turn oversight and efforts to recover trace reliability should focus.",
      "published": "2026-12-03T16:17:18Z",
      "abstract_url": "http://arxiv.org/abs/2612.06002v1",
      "pdf_url": "https://arxiv.org/pdf/2612.06002v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "Curriculum Learning-Based Agent for Approximate Quantum State Preparation",
      "authors": [
        "Marco Mordacci",
        "Michele Amoretti"
      ],
      "abstract": "In this work, a quantum architecture search framework for approximate quantum state preparation (QSP) is proposed. QSP is a challenging task, since the search space grows exponentially with the number of qubits, making the identification of the optimal circuit non-trivial. To address this problem, curriculum learning and reinforcement learning are employed through an agent based on proximal policy optimization and an actor-critic architecture. The objective of the agent is to identify an approximation of $10^{-2}$ of the target state while simultaneously minimizing the number of gates used. At each step, the agent appends a new gate to the circuit and recomputes the fidelity between the approximated state and the target state. Various experiments were conducted on predefined quantum states, specifically W and Dicke$_2$ states, and on randomly generated states.",
      "published": "2026-12-03T15:57:12Z",
      "abstract_url": "http://arxiv.org/abs/2612.05973v1",
      "pdf_url": "https://arxiv.org/pdf/2612.05973v1",
      "categories": [
        "quant-ph",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "TraceMetis: Towards Agent Comprehensibility",
      "authors": [
        "Zhao Zhang",
        "Chao Peng",
        "Peijie Dong",
        "Laiheng Song",
        "Guoqing Wang",
        "Hande Dong",
        "Qiang Lin",
        "Yingfei Xiong"
      ],
      "abstract": "Large language model (LLM) agents now carry out tasks that span hundreds of steps over hours or days, and people increasingly review such runs only at milestones or after they finish. To trust a run, a reviewer must tell which subgoals the agent pursued, which attempts failed, why it changed approach, and what caveats qualify its result; we call this property agent comprehensibility. The trace of a run records every action, yet it answers none of these questions directly: it interleaves actions from different goals, scatters actions serving the same goal across the log, and provides no grouping between a single action and the whole run. Following evidence that people understand purposeful activity as a hierarchy of goals, we reorganize the trace into a goal tree, which attaches each action to the goal it served and each goal to the larger goal it served, up to the user's task, and states for every goal what it set out to do and what it produced. We present TraceMetis, which reconstructs goal trees from unmodified logs of agents such as WorkBuddy, Claude Code, Codex, Cursor, Pi, and Antigravity, and updates them while the agent runs. Because the purpose of an action often becomes clear only from later actions, TraceMetis revises the tree with an LLM as each batch arrives and checks every revision with code. A web viewer draws child goals inside their parents, marks only exceptions such as failures, and links every statement to the raw actions behind it. In a blind pairwise study, 14 agent users compared trees built by six LLMs on 142 of their own sessions. They judged 78.7% of the trees helpful for understanding the run, rising to 86.8% for sessions longer than 450 actions. Trees from GPT-6.1 Sol, Gemini 4 Carbon, and Claude Opus 5.5 were preferred in about 73% of comparisons against the other three LLMs, and preferred trees tended to have more goals and levels.",
      "published": "2026-12-03T15:45:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.05953v1",
      "pdf_url": "https://arxiv.org/pdf/2612.05953v1",
      "categories": [
        "cs.AI",
        "cs.HC",
        "cs.SE"
      ]
    },
    {
      "title": "ESTA-Mem: Compiling Multi-Agent Trajectories into Auditable Memory for High-Resolution Visual Reasoning",
      "authors": [
        "Ziwei Yan",
        "Yunkai Dang",
        "Tianyu Ding",
        "Qi Fan",
        "Wenbin Li",
        "Yang Gao"
      ],
      "abstract": "Cognitive science shows that human visual memory binds observations to their sources for reliable decisions. In recent years, multimodal large language models (MLLMs) have approached human visual reasoning ability, but processing high-resolution images remains challenging. Existing agent methods enhance the visual perception ability of MLLMs, and multi-agent systems further improve complex reasoning by splitting tasks and assigning them to specialized roles. However, as multi-agent interactions increase, the shared history grows longer without clear links between visual findings and reasoning conclusions. Inspired by cognitive science, we propose ESTA-Mem, an Event-Sourced, Typed, and Auditable Memory system that integrates interaction history into an evolving task state. Linked structures explicitly bind candidate answers to corresponding observations and verification records, while a memory agent proposes updates. Each agent receives these relations through a view tailored to its role, avoiding repeated reconstruction from mixed histories. This clarifies the current task state and next steps for each agent, making memory an active driver of multi-agent visual reasoning. We test our method on five high-resolution benchmarks. ESTA-Mem improves the baseline by 2.6 and 4.2 percentage points on V$^\\star$ and TreeBench, respectively, and outperforms the compared memory methods. Results show that memory organization itself matters, improving visual reasoning without stronger models or longer reasoning.",
      "published": "2026-12-03T15:42:09Z",
      "abstract_url": "http://arxiv.org/abs/2612.05939v1",
      "pdf_url": "https://arxiv.org/pdf/2612.05939v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "On the role of Learning Rate in a Mixture-of-Experts ResNets",
      "authors": [
        "Mateusz Pyla",
        "Stanisław Jastrzębski",
        "Igor Podolak"
      ],
      "abstract": "Increasing the learning rate (LR) tends to improve generalisation and robustness. We investigate the role of step size for Mixture of Experts (MoE) models - an increasingly popular paradigm in modern deep learning. Apart from standard learning dynamics, the MoE layers make explicit, in spectable decision for every input. In this work, we analyze mostly MoE ResNets on CIFAR dataset. We observe that larger LR induces route independence for models with equal training error and load balanced. These are particularly visible at the distribution shift cases. We provide geometry-based rationale supporting this phenomenon. We show that the effect is noticeable across various settings with multiple control experiments offering comprehensive empirical benchmarking.",
      "published": "2026-12-03T15:30:52Z",
      "abstract_url": "http://arxiv.org/abs/2612.05919v1",
      "pdf_url": "https://arxiv.org/pdf/2612.05919v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "stat.ML"
      ]
    },
    {
      "title": "Beyond Eigenfunctions: Divergence Principal Functions for Representation Learning",
      "authors": [
        "Ritabrata Ray",
        "Sahil Dharod",
        "Burak Varıcı",
        "Nicholas M. Boffi",
        "Pradeep Ravikumar"
      ],
      "abstract": "Recent work has shown that contrastive representation learning can often be understood as estimating a positive-pair, PMI-like affinity, whose spectral factorization yields useful eigenfunction representations. This paper asks what happens beyond squared-error spectral geometry. Modern representation learning objectives are rarely pure $\\ell_2$ kernel approximation objectives: they use conditional KL, InfoNCE, JS/NCE, Brier, Hellinger, least-squares ratio fitting, and other statistical discrepancies. We show that these discrepancies do not just provide alternative estimators of the same affinity; they induce different local geometries for the extraction of low-rank representations. To formalize this, we introduce divergence principal functions, a loss-consistent generalization of eigenfunctions. Eigenfunctions are recovered as the special case corresponding to squared-error geometry. For smooth discrepancies, we show that divergence principal functions locally solve a weighted spectral approximation problem, with weights given by the curvature of the divergence at the target affinity. This provides a loss-consistent bridge from positive-pair learning objectives to representation geometry and clarifies when spectral representations are appropriate and when they are mismatched to the training objective.",
      "published": "2026-12-03T15:29:59Z",
      "abstract_url": "http://arxiv.org/abs/2612.05914v1",
      "pdf_url": "https://arxiv.org/pdf/2612.05914v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Who Stole My Gravity? Probing Frontier Models Beyond Conventional Play",
      "authors": [
        "Mingyu Zhang",
        "Yan Li",
        "Yanjie Chen",
        "Siyuan Chen",
        "Tianxi Tan",
        "Yuxiang Wu",
        "Mohan Chen",
        "Tianhao Cai",
        "Bowen Ma",
        "Youbin He",
        "Kexuan Zhou",
        "Jiaxin Li",
        "Cewu Lu",
        "Yong-Lu Li"
      ],
      "abstract": "As frontier models become increasingly capable agents, how far can they adapt through interaction when task demands or world dynamics change? Existing benchmarks reveal both progress and limitations, but scores on familiar tasks alone do not distinguish strategy reuse from adaptation through interaction. To probe this distinction, we introduce CounterPlay, an interaction benchmark of 615 tasks across 108 video games. Its diagnostic subset pairs changes to mechanics, goals, and constraints within visually and operationally complex games. Here, matched comparisons connect performance changes to task conditions, available feedback, and response time, providing a basis for diagnosing failures. Among six frontier models, GPT-6 Astra leads overall, yet even the strongest models remain far below human performance in counterfactual adaptation, rapid reaction, and long-term memory. Yet these gaps conceal retained abilities: with prior context available, leading models follow early requirements despite intervening tasks. Moreover, slowdown, feedback-retaining retries, and exploration-refined code recover some initial failures. Together, these findings make capability boundaries testable under changing conditions, connecting failure diagnosis to concrete targets for improving interactive intelligence.",
      "published": "2026-12-03T15:11:23Z",
      "abstract_url": "http://arxiv.org/abs/2612.05882v1",
      "pdf_url": "https://arxiv.org/pdf/2612.05882v1",
      "categories": [
        "cs.AI",
        "cs.CV",
        "cs.LG"
      ]
    }
  ]
};
