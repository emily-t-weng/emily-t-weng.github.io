const PAPERS_DATA = {
  "last_updated": "2026-12-11 14:43:29 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "MI-MMSearch: Multi-Image Vision Centric Benchmark for Multimodal Agentic Search",
      "authors": [
        "Kartik Narayan",
        "Tian Cao",
        "Zhen Yang",
        "Peng Zhou",
        "Vishal M. Patel",
        "Lunbo Xu",
        "Xiaohui Tao",
        "Zhe Gan"
      ],
      "abstract": "Multimodal large language models (MLLMs) are now capable of leveraging external search tools for visual question answering. However, existing multimodal deep research systems still exhibit shallow multimodal reasoning. Current benchmarks typically rely on a single image, after which retrieval and reasoning proceed largely in the textual domain. Likewise, most data generation pipelines remain text-centric, using images primarily as retrieval cues rather than integral components of reasoning. This setup fails to capture challenges such as cross-image evidence aggregation, visual disambiguation, and reasoning over distributed visual context. To quantify these limitations, we introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image, 2-image, and 3-image settings. Our tasks require joint reasoning over interconnected visual and textual evidence distributed across multiple images and external knowledge sources, preventing reliance on single-image or text-only shortcuts. The evaluations of state-of-the-art multimodal search agents on our benchmark reveals significant performance degradation as image cardinality increases, exposing failures in cross-image grounding, planning, and multimodal tool use. These findings highlight the need for deeper integration of visual evidence in future MLLM-based research agents.",
      "published": "2026-12-10T18:59:59Z",
      "abstract_url": "http://arxiv.org/abs/2612.17347v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17347v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.IR"
      ]
    },
    {
      "title": "Cognitive Zeitgeist: Interactive Framework to map how Tools impact Humans",
      "authors": [
        "Nataliya Kosmyna",
        "Eugene Hauptmann",
        "Diane Balallo",
        "Pattie Maes"
      ],
      "abstract": "Humans are fragile species, we evolved to survive in societies, working together, relying closely on how we model other humans' performance and behaviors, ultimately making information our survival currency. Cognitively, there is a tax on all information we input, output, process, keep, remember, and even when we forget. We built tools to help ourselves with all types of cognitive tasks, from students who are learning to older adults living with neurodegenerative diseases such as Alzheimer's or other forms of dementia. The distribution of our cognitive efforts around how we process information splintered starting with the first songs, cave paintings and all the way to the written books, calculators, websites, mobile phones, Large Language Models (LLMs), Brain-Computer Interfaces (BCIs). This work addresses the spectrum of cognitive abilities impacted by use of multitude of our current and future technologies, providing the summary for future cognitive anthropologists to dig deeper. We offer a multidimensional framework to map the impact on human cognition in temporal, attentional, augmentation, diminishment, and other dimensions. Our framework builds upon analysis of over 160 papers and provides an overview of each tool in the proposed framework and its cognitive impact on each age group. Finally, we introduce KChart interactive tool to be able to track the impact on the human cognition and differentiate between multiple tools.",
      "published": "2026-12-10T18:58:48Z",
      "abstract_url": "http://arxiv.org/abs/2612.17326v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17326v1",
      "categories": [
        "cs.HC",
        "cs.AI"
      ]
    },
    {
      "title": "On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models",
      "authors": [
        "Tommaso Green",
        "Ava Batchkala",
        "Henry Conklin",
        "Seraphina Goldfarb-Tarrant"
      ],
      "abstract": "On-policy self-distillation (OPSD) is a post-training technique in which a model teaches itself by distilling from a copy which is granted privileged context, such as the ground-truth answer to the task. It has been reported to match or outperform reinforcement learning with verifiable rewards, such as GRPO, while producing much shorter reasoning. However, on some tasks OPSD cuts reasoning so aggressively that accuracy drops sharply, a phenomenon called thinking collapse. Using the framework of usable, or $\\mathcal{V}$-, information, we find that the longer and more relevant to the answer the privileged context is, the more the student shortens its reasoning. Yet this shortening turns into collapse when the privileged context is a model-generated rollout for the task, most strongly the model's own. To explain why, we draw on a classic distinction from cognitive neuroscience between slow, deliberate thinking (controlled) and fast, practised responses (automatic). Like repeated practice, OPSD can make reasoning automatic: the model gains little usable information about the correct answer from its reasoning. Such automatic reasoning no longer matches its effort to the task: it cuts most where the model reasoned longest before training, leading to performance degradation as task difficulty increases, even outside the training domain. We additionally uncover a previously undocumented failure mode of OPSD: students inherit the teacher's trust in context, which makes them easier to misalign when that context is malicious, a risk for robustness and safety. Thinking collapse is thus practice-driven automatisation rather than a training fault.",
      "published": "2026-12-10T18:57:36Z",
      "abstract_url": "http://arxiv.org/abs/2612.17319v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17319v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Learning Without Looking Back: Spherical Prototype Routing and Chebyshev Adaptation for Domain-Incremental Learning",
      "authors": [
        "Soham Lahiri",
        "Bikash Santra"
      ],
      "abstract": "Domain-incremental learning (DIL) requires adapting to sequential domains without catastrophic forgetting or access to domain identities at inference. We propose ScePA, a rehearsal-free framework that integrates spherical prototype-based domain routing with parameter-efficient continual adaptation. First, our k-nearest-neighbor Domain Spherical Codebooks (kNN-DSC) identify domains by aggregating top-$k$ cosine similarities over spherical prototypes constructed from frozen DINOv3 features. Second, we introduce domain-specific low-rank adaptation of higher-order Chebyshev coefficients in a pretrained Kolmogorov--Arnold Network (ChebyKAN), with GPM-inspired null-space initialization to mitigate cross-domain interference. Third, a regularized shared classifier reduces parameter overhead while limiting forgetting through weight anchoring and cosine constraints. Experiments across six DIL benchmarks demonstrate strong routing and classification performance with limited forgetting. On DomainNet, kNN-DSC achieves $91.01\\%$ routing accuracy and $88.28\\%$ macro-F1, exceeding the strongest baselines by $6.72$ and $8.06$ percentage points, respectively. ScePA achieves oracle/routed average accuracies of $75.45/74.29\\%$, $91.30/91.56\\%$, and $99.54/99.54\\%$ on DomainNet, Office-Home, and PACS, respectively, with oracle accuracy gains of $6.34$, $2.70$, and $0.70$ points over the strongest reported baselines. These results demonstrate the effectiveness of combining explicit domain routing with interference-aware coefficient-space adaptation for rehearsal-free DIL.",
      "published": "2026-12-10T18:56:02Z",
      "abstract_url": "http://arxiv.org/abs/2612.17312v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17312v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead",
      "authors": [
        "Jessica Bader",
        "Mateusz Pach",
        "Serge Belongie",
        "Bartosz Zieliński",
        "Dawid Rymarczyk"
      ],
      "abstract": "Telling whether a video plays forward or backward, the Arrow of Time (AoT), is a natural test of temporal understanding in video and world models. We revisit evaluations of AoT and reveal that asymmetric video codec artifacts persist in videos and their embeddings, providing shortcuts to solving the AoT. To investigate reliance on these cues, we introduce two complementary approaches: COCOCHAOS measures sensitivity to video codec information, and AoT Codec-Free evaluates performance when video codec cues are unavailable. Using two common evaluation paradigms, probing and violation of expectation, we find that AoT assessment is sensitive to video codec artifacts, suggesting that some performance previously attributed to semantic AoT understanding may instead arise from video codec shortcuts. Code is available at https://github.com/gmum/aot-cheat.",
      "published": "2026-12-10T18:46:25Z",
      "abstract_url": "http://arxiv.org/abs/2612.17284v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17284v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Learning Acoustic Scene Decomposition",
      "authors": [
        "Yiduo Hao",
        "Zitong Lan",
        "Mingmin Zhao"
      ],
      "abstract": "We study the problem of decomposing a single audio recording into the latent factors that produced it: the dry audio of each source and the room impulse response (RIR) through which it reaches the listener. Existing methods tackle pieces of this problem in isolation, focusing on RIR estimation, audio source separation, or dereverberation, typically under single-source assumptions. We instead pose it as a single inverse problem and present ASCEND, a diffusion-based framework that recovers all components jointly. Our key idea is that a correct decomposition, when re-rendered through the known acoustic forward model, must reproduce the input mixture. We turn this into an inference-time signal via consistency-guided sampling for both diffusion and flow matching: at every sampling step, we re-render the current estimates, measure the mismatch with the input, and use its gradient to guide sampling. We use a transformer model with attention that operates both within and across audio source streams. On large-scale simulated benchmarks, ASCEND outperforms task-specific baselines on RIR estimation and dry-source extraction, with gains that transfer zero-shot to real-world recordings.",
      "published": "2026-12-10T18:35:09Z",
      "abstract_url": "http://arxiv.org/abs/2612.17263v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17263v1",
      "categories": [
        "cs.SD",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems",
      "authors": [
        "Yueli He",
        "Haotai Weng",
        "Aavyan Kapoor",
        "Eugene Wu",
        "Nairen Cao",
        "Qian Xie"
      ],
      "abstract": "Choosing a model for each role in an LLM workflow requires comparing complete assignments on task quality and deployment cost. Evaluating every assignment becomes expensive as the number of roles and candidate models grows. AgentOpt is a framework-agnostic software package for evaluating and selecting LLM agent configurations. It tracks model usage, cost, and latency while evaluating candidate model assignments. Building on the single-objective search in v0.1, v0.2 adds Pareto recommendations over task quality and deployment cost. The core algorithm for these recommendations, Cost-Coupled Gittins (CC-Gittins), uses the coupling between evaluation and deployment costs to decide which assignments to evaluate next. An interactive interface lets developers follow the search and inspect the recommended configurations before choosing one that fits their deployment budget. Our companion study evaluated CC-Gittins through offline replay on eight benchmarks spanning two to five roles and up to 1,681 candidate assignments. At the checkpoint corresponding to 30% of exhaustive evaluation cost, mean precision against the empirical reference Pareto frontier ranged from 82% to 100%, and mean recall ranged from 65% to 100% across benchmarks. Results for each fixed benchmark matrix were averaged over 20 search seeds.",
      "published": "2026-12-10T18:12:47Z",
      "abstract_url": "http://arxiv.org/abs/2612.17228v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17228v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.MA",
        "cs.SE"
      ]
    },
    {
      "title": "MatterGen2: Inverse design of inorganic materials with up to 100 atoms",
      "authors": [
        "Daniel Zügner",
        "Andrew Fowler",
        "Max Großmann",
        "Daniel de Souza",
        "Bastiaan S. Veeling",
        "Cristiana Diaconu",
        "Arnab Mondal",
        "Yuhyun Cha",
        "Rui Jiao",
        "Yeqi Bai",
        "Fabian L. Thiemann",
        "Rafał Karczewski",
        "Rianne van den Berg",
        "Luigi Carratino",
        "Maik Riechert",
        "Hannes Schulz",
        "Deniz Gunceler",
        "Ryota Tomioka",
        "Roberto Sordillo",
        "Rosa De Rosa",
        "Shoko Ueda",
        "Tian Xie",
        "Claudio Zeni",
        "Robert Pinsler"
      ],
      "abstract": "Generative models promise to accelerate materials discovery by directly proposing candidates that meet target properties. Yet most existing models struggle to generate stable, symmetric structures with more than 20 atoms, restricting the potential search space. We present MatterGen2, a diffusion model for generating highly symmetric structures with up to 100 atoms that is adaptable to inverse design tasks via iterative fine-tuning. Compared with MatterGen, our model is trained on 3.8 times as many structures and has a more expressive architecture with ten times as many parameters, yet generates structures almost 70 times faster. In contrast to other generative models, MatterGen2 generates structures with more than 20 atoms of which, on average, 20% meet our stability, uniqueness, and novelty criteria. These criteria require symmetry and reduce overcounting of alloys of known structures as novel. We also demonstrate that MatterGen2 explores materials beyond the reach of element substitution by proposing stable structures from more than 8,000 novel structure prototypes. Finally, we show that MatterGen2's performance in unconditional generation transfers to inverse design. When steered towards materials with both a wide band gap and a high dielectric constant, the model generates 260 structures that meet our criteria and satisfy the targets when validated with first-principles calculations. This results in a nine-fold increase over the number of structures we found by screening our training data.",
      "published": "2026-12-10T18:06:46Z",
      "abstract_url": "http://arxiv.org/abs/2612.17224v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17224v1",
      "categories": [
        "cond-mat.mtrl-sci",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Algebraic Velocity Fields: Structured Neural Parameterizations for Flow Matching",
      "authors": [
        "Adhiraj Banerjee"
      ],
      "abstract": "We introduce \\emph{Algebraic Velocity Fields} (AVF), structured neural predictors that replace direct velocity prediction with explicit additive and multiplicative interactions in flow matching. We develop learned and gated affine residuals (LearnedAffine, GatedAffine), observation- and state-mediated affine predictors (ObsAffine, StateAffine, DualAffine), and an endpoint-safe path-derived predictor (PathAffine). AVF retains the probability path and aggregate regression objective while exposing velocity allocation and numerical integration. We derive sharp conditional-risk and transport bounds, learning-geometry identities and allocation-dependent solver guarantees. The mathematical results underlying all eight principal claims are machine-checked in Lean~4, with 323 audited theorem declarations and no nonstandard axioms. Analytical screening and 798 trained configurations, with three seeds per recipe, establish their utility in generative transport, nine controlled corruption mechanisms, natural-image restoration and speech denoising. LearnedAffine reduces field MSE by 21.8--33.6\\% across four generative laws and improves image PSNR in all 54 matched four-NFE comparisons. DualAffine improves conditional field accuracy in 25/27 comparisons. In a Gaussian witness, geometry-aligned AVF achieves lower field MSE than both unrestricted and contrast-certified direct predictors. In speech denoising, DualAffine and O-terminal improve SI-SDR, PESQ, STOI, DNSMOS OVRL and WER over the matched direct predictor in all six dataset--seed comparisons at four Euler NFE. PathAffine improves exponential integration in controlled restoration. These results motivate structured velocity prediction as a design principle for flow matching.",
      "published": "2026-12-10T17:59:18Z",
      "abstract_url": "http://arxiv.org/abs/2612.17207v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17207v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Membrane Intelligence | Heart QC and DIWER: Architecture Level Hallucination Control Through Deterministic Governance, Evidence Reasoning, and Auditable Large Language Models",
      "authors": [
        "Cristian Rodriguez Albagli",
        "Brianna Mitchell",
        "Mugdha Daftardar",
        "Hardik Kolisetty"
      ],
      "abstract": "Large Language Models remain vulnerable to context bottlenecks, hallucinations, black-box reasoning, and non-reproducible safety guarantees, limiting their reliability in regulated settings and high-stakes environments. We propose a novel architecture known as Membrane Intelligence. This paper presents Heart QC, the multi-stage quality control mechanism embedded within membrane intelligence, an architecture designed to govern candidate knowledge as admitted, deferred, rejected, abstained from, or quarantined before entering active memory. Heart QC evaluates candidate knowledge such as facts, rules, or inferences through a sequential six-stage pipeline: precision validation, contradiction detection, entropy gating, interference analysis, governance scoring, and spectral guard. The architecture combines these mechanisms through deterministic reasoning paths, symbolic features, high-entropy facts, and explicit provenance to enforce conclusions that are both reproducible and auditable. Instead of treating hallucination as a post-hoc filter, Heart QC mitigates safety as an architectural governance control; where safety is mathematical, not heuristic. Knowledge that is defined as uncertain or structurally unsafe is rejected from entering the active memory state. Evaluation reports a reduction in observed hallucinations from 24% in the Chat-GPT baseline to 0% observed in the Heart QC governance condition, with a reported latency below 1 ms. Heart QC additionally enforces formal safety guardrails designed to ensure component-wise monotonicity across all admitted knowledge. Deterministic Interference-Weighted Ensemble Reasoning (DIWER) works alongside Heart QC by maintaining multiple proof paths, modeling evidence agreement and conflict, and supplying reproducible confidence and interference signals to governance decisions.",
      "published": "2026-12-10T17:52:21Z",
      "abstract_url": "http://arxiv.org/abs/2612.17197v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17197v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking",
      "authors": [
        "Cristian Gutierrez-Gomez",
        "Arnau Ayguade",
        "Bernat Homs",
        "Emanuele Parisi",
        "Razine Moundir Ghorab",
        "Gokcen Kestor",
        "Miquel Moreto",
        "Dario Garcia-Gasulla"
      ],
      "abstract": "Design verification is central to hardware development, where creating sufficient tests and closing design coverage remain key challenges. Existing post-training methods for LLM-based design verification pose testbench generation primarily as a stimulus-generation task optimizing for coverage, leaving functional checking largely unexplored. While stimulus generation can be supervised using a golden design and coverage, functional checking also requires a diverse population of faulty design variants to distinguish correct from incorrect behavior. This creates a scaling challenge, as each testbench must be evaluated against multiple variants for rich supervision. To address this, we programmatically generate hidden populations of netlist-level mutations. Building on this, we introduce CheckmateRTL, an end-to-end post-training recipe for SystemVerilog testbench stimulus-generation and functional checking. Our approach combines teacher distillation with reinforcement learning from verifiable rewards (RLVR) across syntax, stimulus, and checking objectives via six verifiable rewards. Applied to 9B and 27B models on CVDP non-agentic tasks, our 27B model surpasses frontier models GLM-5.2-FP8 (753B) and Kimi-K2.5 (1T). Despite non-agentic training, it also transfers to CVDP Heavy Agentic. The largest gain is in functional checking, where our 27B model reaches 36.2% pass@1 on non-agentic CVDP cid013, 12.8% points ahead of frontier and RTL-specialized baselines. Our pipeline uses exclusively open-source tooling. We also port existing design verification benchmarks from commercial EDA tools to open-source alternatives and openly release the benchmark ports, datasets, and trained models.",
      "published": "2026-12-10T17:41:48Z",
      "abstract_url": "http://arxiv.org/abs/2612.17179v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17179v1",
      "categories": [
        "cs.AR",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "ASSAY: Testing Harness Edits Where the Agent Fails",
      "authors": [
        "Yang Meng",
        "Jiachun Li",
        "Qizheng Zhang",
        "Zhenya Liu",
        "Zhuokai Zhao",
        "Yuxin Chen"
      ],
      "abstract": "Automatic harness evolution improves LLM agents by editing the prompts, tools, memory, and control logic around a frozen model. Each round uses failed trajectories to guide edits and tests whether those edits help, but trajectory outcomes serve neither step well. An outcome does not say where the run went wrong, since it arrives only at the end of the episode; nor does a pass say the edit helped, since a rerun may succeed with the original harness or along a path where the edit never activates. We introduce ASSAY, which treats each candidate edit as a hypothesis about what would happen if the harness intervened at a particular execution state. ASSAY organizes trajectories into a prefix tree to identify states where successful and failed runs diverge. It then branches from the same state and conducts paired counterfactual runs with and without the edit. Finally, a sequential test repeats these paired runs on held-out states unseen during proposal generation and keeps the edit only if it still helps. Across WebShop, ScienceWorld, AppWorld, and GAIA2 with Qwen3.8-27B and DeepSeek V4.1-Flash, ASSAY achieves the highest test score among the evolution methods in all eight settings we evaluate, on average 5.6 points above the strongest baseline under the same rollout budget.",
      "published": "2026-12-10T17:37:56Z",
      "abstract_url": "http://arxiv.org/abs/2612.17171v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17171v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "An Audit Framework for Forecast Influence, Latent Localization, and Channel Coupling in Multivariate Forecasting",
      "authors": [
        "Muyan Anna Li",
        "Manikandan Ravikiran",
        "Aditi Gautam"
      ],
      "abstract": "Auditing a multivariate forecaster requires distinguishing target-specific forecast influence, latent localization, and latent coupling. We present a post-hoc framework that separates these questions. Forecast Jacobian and forecast Shapley rank auxiliary channels at each forecast horizon while keeping the target observed. Channel-level embedding-transition scores form a scale-conditioned cumulative-depth--channel tensor for latent localization. Vector-valued Harsanyi second differences quantify latent coupling. Each diagnostic has a matched test: forecast deletion and donor replacement, leave-one-channel-out latent intervention, or cross-channel-pathway bypass. Across four forecasting interfaces on matched datasets, forecast Shapley outperforms random rankings on every interface but does not consistently beat the strongest baseline. Forecast Jacobian achieves higher average deletion scores than Integrated Gradients on every interface at substantially lower computational cost. Both forecast rankings remain better than random under donor replacement, although their magnitudes change, demonstrating intervention dependence. For latent localization, Jacobian-flow scores agree with leave-one-channel-out effects (rho = 0.776; 1.85-fold top-decile enrichment), but a normalized residual of 1.859 shows that they do not accurately reconstruct the full latent transition. The coupling statistic drops approximately four orders of magnitude when an exposed cross-channel mixing pathway is bypassed. These results support distinct, empirically bounded diagnostics rather than a single universally valid importance score.",
      "published": "2026-12-10T17:35:18Z",
      "abstract_url": "http://arxiv.org/abs/2612.17169v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17169v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Do LLMs Notice Implausible Tabular Values During Prediction?",
      "authors": [
        "Hoon Cho",
        "Emily Black"
      ],
      "abstract": "Large language models (LLMs) are increasingly used for decision support in high-stakes domains such as healthcare, where tabular inputs may contain erroneous inputs that show up as out-of-distribution (OOD) values, potentially leading to incorrect diagnoses or other impactful decisions. In this work, we study (1) how well LLMs flag OOD inputs and (2) how such inputs influence predictions. We introduce a controlled perturbation framework for measuring the effects of OOD inputs, and define metrics for three behaviors: explicit flagging of OOD values, ignoring OOD values (no observed impact), and silent shifts, where predictions change as a result of OOD perturbations, but the model does not explicitly flag the abnormal input in its rationale. Across three clinical prediction tasks and eight LLMs, we find that models rarely flag OOD values--in some cases as little as 1% of the time--and frequently exhibit silent shifts. Abnormality-aware prompting partially mitigates these failures but produces inconsistent improvements.",
      "published": "2026-12-10T17:27:17Z",
      "abstract_url": "http://arxiv.org/abs/2612.17152v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17152v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Learning to Prune: Lifted DFAs for Automated Temporal Planning",
      "authors": [
        "Kush Grover",
        "Alessandro La Farciola",
        "Mattia Guiotto",
        "Nicola Saccomanno",
        "Andrea Micheli"
      ],
      "abstract": "Automated planning is a foundational area of AI whose goal is domain-independent problem solving. This generality comes at a cost: scalability is a long-standing issue. A recent trend addresses it by using machine learning to automatically specialize planners for a given domain, typically by learning search guidance such as heuristics or ranking functions. In this paper, we propose a framework that instead learns pruning rules, expressed as collections of Deterministic Finite Automata (DFA), from a dataset of plans and ``bad'' traces. We introduce two object-abstractions that let us learn and monitor a set of DFAs at the lifted level, generalizing to an arbitrary number of objects. Our approach is defined for temporal numeric planning and builds on standard automata-learning techniques. Experiments demonstrate its effectiveness across a variety of benchmarks.",
      "published": "2026-12-10T17:20:06Z",
      "abstract_url": "http://arxiv.org/abs/2612.17144v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17144v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Validating the Decision Basis of LLM Resume Screeners",
      "authors": [
        "Hoon Cho",
        "Eliza H. Berman",
        "Emily Black"
      ],
      "abstract": "Large language models (LLMs) are increasingly used to screen job applicants, raising concerns about their efficacy and fairness. Existing audits of LLM hiring examine decisions: whether outcomes differ across demographic groups, or whether more qualified candidates are preferred in aggregate. Such audits cannot reveal how a model weighs each qualification, or whether it weighs them the same way for different applicants, both of which bear on legal requirements to demonstrate whether a screening procedure is job-related. We introduce a framework for validating an LLM's decision basis: how much each job-relevant qualification counts toward the model's evaluation score of an individual applicant, measured through controlled changes to resumes. Applying the framework to ten models, synthetic and real resumes, and seven job postings, we find improving a single qualification on a resume leaves its score effectively unchanged or even lower in 24% of tests. Models also weigh qualifications differently depending on which of two accepted options a resume lists, such as experience in C or C# when the job posting allows both (16%), or on the applicant's name (20%). These differences often occur without detectable changes in overall scores, and rarely appear between demographic groups, allowing them to evade both decision-level and group-level audits.",
      "published": "2026-12-10T17:17:55Z",
      "abstract_url": "http://arxiv.org/abs/2612.17139v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17139v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping",
      "authors": [
        "Jiaojiao Han",
        "Zhenjie Wan",
        "Xiujin Liu",
        "Jinman Zhao",
        "Minghao Guo",
        "Mengru Wang",
        "Julian McAuley",
        "Xin Xu"
      ],
      "abstract": "Sparse Autoencoders (SAEs) have improved the interpretability of large language models (LLMs) by decomposing dense representations into sparse features, but explaining these features remains a significant challenge. Recent agentic explainers tackle this problem by iterative hypothesis refinement and activation-based tests. However, refinement can continue even when additional tests yield only marginal improvements, resulting in substantial token consumption. To address this inefficiency, we propose CAFE (Cost-efficient Agentic Feature Explanation), which introduces a stagnation-aware handoff rule to terminate unproductive refinement and uses TokenChange as complementary output-side evidence for terminal verification. CAFE, this automated SAE feature explanation framework, is evaluated on SAEs from different model families with multiple runs. The extensive experiments show that CAFE can substantially reduce token consumption for iterative explanation workflows while maintaining competitive explanation quality, compared to the existing iterative agentic baselines. Further ablations show that stagnation-aware handoff reduces token consumption relative to longer fixed iteration budgets, while additional TokenChange evidence mostly benefits explanation quality. Overall, CAFE achieves a favorable trade-off between explanation quality and token consumption.",
      "published": "2026-12-10T17:08:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.17119v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17119v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Predictive Dual Ascent for Safe Reinforcement Learning",
      "authors": [
        "Ayoub Belouadah",
        "Sylvain Kubler",
        "Yves Le Traon"
      ],
      "abstract": "Primal-dual methods are widely used for safe reinforcement learning (RL), but their reactive multiplier updates respond to constraint violations only after they occur, producing oscillatory dynamics and poor safety-reward trade-offs. In this paper, we revisit primal-dual safe RL through the lens of Variational Inequalities (VI) and trace this behavior to a structural degeneracy, where the symmetric part of the primal-dual operator's Jacobian has a vanishing multiplier block, so the dual direction receives no direct curvature. To address this, we propose Predictive Dual Ascent (PDA), a lower-triangular preconditioning that injects curvature into the multiplier direction while provably preserving the solution set of the constrained problem and, under local conditions, yielding a locally stable update. Its coefficient is set by the primal step size rather than tuned, and it admits a predictive interpretation in which the multiplier ascends on a first-order estimate of the post-update constraint value, anticipating the policy step's effect on future feasibility rather than reacting only to current violations. Experiments on 8 Safety Gymnasium benchmarks show that PDA achieves the highest feasible return on 6 tasks, reduces cumulative cost regret by 34.3% on average relative to the Lagrangian baselines, and lowers average next constraint value prediction error by 13.4%.",
      "published": "2026-12-10T16:58:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.17100v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17100v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Consensus-Gated Lateral Prompting for Mathematical Discovery",
      "authors": [
        "Matteo Fischetti"
      ],
      "abstract": "Frontier LLMs can execute deep mathematical reasoning, yet routinely become trapped in familiar \"idea basins.\" We present Consensus-Gated Lateral Prompting (CG-Lateral), a reproducible black-box multi-agent protocol separating two complementary layers: (i) verification-disciplined orchestration combining parallel waves, counterexample-only auditing, hard answer quarantine vs. conditional framing tabu memory, and--for open conjectures--a cumulative certified ledger with parallel cross-family dual auditing; and (ii) stall-gated de Bono Provocation Operations (PO). Deployed on publicly available frontier Google Gemini, Anthropic Claude, and OpenAI GPT models (as of Dec. 6, 2026) across instances from AlphaEvolve, FrontierMath, geometric covering catalogues, and classical conjectures, the open-research protocol yielded a curated existence case series of 28 Zenodo preprints (13 closed, 15 proved subcases; median active wall-clock 3.8 h; author-logged PO attribution on 10/28). Every archive carries a Lean 4 kernel check (27 zero-dependency Pure Lean 4.36.0; 7 pure + 1 Mathlib/native_decide full statements, 18 finite/algebraic certificate cores, 2 axiomatic interfaces with external DRAT checkers). Five end-to-end journeys trace verbatim cues, audit catches, and Lean 4 formalization alongside non-PO contrast cases. Controlled open-weight ablations (Qwen3.5-9B, Qwen3-32B-FP8; 2,560 matched-cap plus 280 nominal-budget evaluations per method) show that under matched caps accuracy differences vs. Adaptive-Consistency, Wave44-Simple, and Maj@8 are non-significant (not replicating the nominal Block 1 lead over Maj@8), static automated PO templates remain indistinguishable from zero, and 4-wide wave parallelism cuts solver latency by 1.5-2.1x vs. sequential Adaptive-Consistency (while remaining slower than Maj@8 and Wave44-Simple).",
      "published": "2026-12-10T16:43:56Z",
      "abstract_url": "http://arxiv.org/abs/2612.17067v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17067v1",
      "categories": [
        "cs.AI",
        "cs.LG",
        "math.OC"
      ]
    },
    {
      "title": "Evidence-Grounded OTC Medication Identification with Compact Models and a Large Language Model",
      "authors": [
        "Jibin Joseph"
      ],
      "abstract": "An over the counter medicine name may refer to several products with different active ingredients. Identifying the correct formulation therefore requires both matching product details and recognizing when the available evidence is insufficient. This study compares XGBoost, a hybrid Set Transformer with 881,513 trainable parameters, an untuned Gemma 4 31B model, and a deterministic FDA and RxNorm resolver. A source grounded benchmark was constructed from official drug listings and labels. The comparison uses 230 selected validation cases across 153 medication family groups. Joint accuracy was 79.57% for XGBoost, 83.91% for the Set Transformer pipeline, and 84.35% for Gemma. Gemma was substantially better at ingredient and formulation identification. The compact systems correctly abstained on all 22 designated ambiguous requests after deterministic verification, but also withheld answers unnecessarily. Verification increased the hybrid pipeline's joint accuracy by 9.13 percentage points. The results suggest that compact, evidence-grounded systems can approach the overall score of a larger language model on a constrained task, although their final reliability depends strongly on rules applied after learned prediction.",
      "published": "2026-12-10T16:32:12Z",
      "abstract_url": "http://arxiv.org/abs/2612.17051v1",
      "pdf_url": "https://arxiv.org/pdf/2612.17051v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    }
  ]
};
