const PAPERS_DATA = {
  "last_updated": "2026-12-22 06:23:24 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "VS-Code Bench: Evaluating Coding Agents as General-Purpose Visual Problem Solvers",
      "authors": [
        "Lai Wei",
        "Yatai Li",
        "Junhao Zhou",
        "Xing Wang",
        "Jin Wang",
        "Xiaoyu Chen",
        "Xuerui Qiu",
        "Xiangyu Zou",
        "Jun Lan",
        "Huijia Zhu",
        "Weiqiang Wang",
        "Yue Wang",
        "Linghe Kong",
        "Weiran Huang"
      ],
      "abstract": "Visual generative models based on diffusion or flow matching produce high-fidelity images and videos by aligning prompts with visual content in learned latent spaces. These spaces are opaque: when generation or editing fails, the error is difficult to trace directly to its source or correct in isolation. In contrast, programs offer an explicit, compositional alternative. Building on this explicit representation, coding agents powered by multimodal large language models can reason about a scene and compose it from visual primitives (e.g., in SVG, Pillow, or Blender), enabling precise control over task requirements while making individual drawing operations traceable to editable code. Moreover, executable code provides a shared interface for image and video generation, editing, and pixel-level prediction, allowing language models to tackle all task types through the same autoregressive next-token prediction mechanism. To study how well coding agents turn reasoning into visual outputs through code, we introduce ViSual-Code Bench (VS-Code Bench), extending multimodal evaluation beyond visual understanding to visual production and pixel-level prediction. VS-Code Bench comprises 1,373 instances, with 523 for image generation and editing, 500 for video generation and editing, and 350 for seven pixel-level vision tasks. We compare language models against open-source visual generative models and task-specific vision models using source-derived evaluation criteria, with documented adaptations. Coding agents excel at structured tasks and can even transfer styles across subjects. Their strengths extend to pixel-level prediction, where GPT-6.3 Astra with Codex beats specialists on five of seven tasks, though its denoising lead hinges on one exact reconstruction. Yet visual generators still lead on some appearance and motion metrics, pointing to a gap between precision and realism.",
      "published": "2026-12-21T08:11:29Z",
      "abstract_url": "http://arxiv.org/abs/2612.34255v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34255v1",
      "categories": [
        "cs.CV",
        "cs.AI"
      ]
    },
    {
      "title": "Where Does Capability Go? Decomposing the Cost of Compressing LLMs into Recurrent-Depth Students",
      "authors": [
        "Da-Yi Wu",
        "Xuyang Wu"
      ],
      "abstract": "Compressing a large language model into a smaller student trades away capability, but it is rarely clear which capability is lost or why. We study this with Progressive Fold Compression~(\\pfc): we distill Qwen3-4B into recurrent-depth students that share and iterate a block of middle layers, storing 22.6\\% fewer parameters. A controlled ladder of four models trained under one recipe attributes the MMLU gap, step by step, to the distillation recipe ($-25.0$pp), capacity compression from folding ($-9.2$pp), and reduced effective depth ($-11.1$pp). Near-chance natural language understanding (NLU) accuracy is not intrinsic to distillation: a full-capacity student retains 44.9\\% MMLU. At equal stored parameters, folding beats an identically trained non-shared student on perplexity, and on NLU against a single run that collapses. Fold placement trades perplexity for knowledge, and NLU collapse is placement- and budget-sensitive: one placement collapses in all three seeds until the per-GPU batch, and hence the token budget, is doubled. A jointly trained halting policy lowers expected fold FLOPs by up to 48.6\\% under soft-mix evaluation. Post-hoc fine-tuning on teacher reasoning traces and RL raise GSM8K from 3.9\\% to 31.2\\% at full capacity but to at most 8.4\\% when folded, while MMLU moves by at most 3.4pp.",
      "published": "2026-12-21T07:59:06Z",
      "abstract_url": "http://arxiv.org/abs/2612.34239v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34239v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "A Complexity-Aware and Multidimensional Benchmark for Evaluating Large Language Models in Clinical Decision-Making and Hospital Operations",
      "authors": [
        "Jiahui Niu",
        "Xin Ma",
        "Lizhou Fan"
      ],
      "abstract": "Large language models (LLMs) are increasingly explored for clinical decision support and hospital operations, but their ability to solve medical problems with distinct computational structures remains unclear. We developed a complexity-aware benchmark encoding decision tasks through entities, attributes, rules, constraints, and outputs. It covers nine task families spanning polynomial-time (P), NP-complete feasibility, and NP-hard optimization, with 100 paired medical and symbolic instances per family across ten scales. We evaluated eight LLMs for answer correctness, solution feasibility, failure patterns, and optimization quality, using a distance-sensitive reference score ($S_d$) for NP-hard tasks. Our findings revealed substantial differences in model performance across computational complexity classes, with weighted accuracy highest on P tasks and lowest on NP-hard tasks. GPT-5.6 Sol achieved the highest weighted accuracy in all three classes. Scale effects also varied: accuracy declined with increasing scale in P tasks, showed no consistent trend in NP-complete tasks, and depended on task structure in NP-hard tasks. Correspondingly, token-limit errors were prominent in P and NP-complete tasks, whereas optimization errors dominated NP-hard tasks. Task-specific analyses linked these computational failures to clinical and operational decisions. Further analysis of NP-hard tasks showed that effective-answer counts and optimization quality were not consistently aligned. Paired comparisons further showed that the accuracy advantage of symbolic representation diminished across complexity classes, whereas medical framing was associated with higher optimization quality in diagnostic optimization. Together, these findings characterize the computational capabilities and limitations of LLMs in structured medical decision-making beyond answer accuracy alone.",
      "published": "2026-12-21T07:36:13Z",
      "abstract_url": "http://arxiv.org/abs/2612.34210v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34210v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "AgenticDTCO: LLM-Guided Design-Technology Co-Optimization with Partial Cell Characterization and In-Loop Instance-Level Vt Assignment",
      "authors": [
        "Guoyao Cheng",
        "Baokang Peng",
        "Lining Zhang",
        "Runsheng Wang"
      ],
      "abstract": "Design-technology co-optimization (DTCO) improves system power and performance, but each technology setting requires a costly cell-to-system EDA evaluation. Existing searches select candidates and allocate budgets by preset rules and defer threshold voltage ($V_{\\mathrm{t}}$) assignment until after the technology search, so they cannot follow the results as they arrive. We therefore present AgenticDTCO, in which a large language model controller decides in every round which candidates to probe, which cell libraries to complete, and which designs to evaluate. It combines partial cell characterization with in-loop instance-level $V_{\\mathrm{t}}$ (iVt) assignment. Partial cell characterization corrects the predictions of a candidate before its library is completed, reducing the power and period prediction errors from 1.60% and 1.14% to below 0.2%. In-loop iVt assignment lets variants of evaluated designs compete with new technology settings, so that mixed-$V_{\\mathrm{t}}$ results guide candidate selection during the search. On an ASAP7 multiply-accumulate array, AgenticDTCO with 30 system evaluations nearly matches the hypervolume that the same loop with preset rules reaches with 90, with 71.4% less total time, and exceeds a sequential flow with post-search $V_{\\mathrm{t}}$ assignment by 28.2%.",
      "published": "2026-12-21T07:32:43Z",
      "abstract_url": "http://arxiv.org/abs/2612.34201v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34201v1",
      "categories": [
        "cs.AR",
        "cs.AI"
      ]
    },
    {
      "title": "DemoChain: Decoupled Motion-Chain for Multi-Action Video Generation",
      "authors": [
        "Xuehan Hou",
        "Hongyu Zhang",
        "Ailing Zhang",
        "Ruochong Zheng",
        "Yufan Deng",
        "Yuxin Qin",
        "Mulan Yang",
        "Chang Liu",
        "Jie Chen"
      ],
      "abstract": "Multi-action human video generation aims to produce a video where a character performs a coherent sequence of multiple actions from reference images and textual prompts. Existing Image-to-Video (I2V) models often fail to produce complete, logically ordered motions due to inherent difficulties in complex temporal reasoning. In this work, we present DemoChain, a novel decoupled paradigm that reframes this problem by separating high-level action planning from low-level visual rendering. Our core idea is to distill physical motion priors from Multimodal Large Language Models (MLLMs) in a \"Motion-Chain\" manner to guide the generation process. First, in the action planning stage, we introduce the Key Motion Reasoning module, which leverages the physical motion priors embedded in the MLLM to generate fine-grained and descriptive prompts. This translates a concise user prompt into fine-grained textual descriptions capturing the latent kinematic principles of each action. Subsequently, to better leverage the distilled physical priors, we propose a Motion Prior Visualization module. By visualizing the descriptions with an image proxy and then purifying them into background-invariant skeleton sequences, this module translates abstract textual priors into explicit geometric constraints. These skeletons are then served as direct spatiotemporal guidance for a pretrained I2V model, steering the generation process to ensure precise motion execution while maintaining character consistency. Experiments on our Multi-Action Human Animation (MAHA) benchmark show that DemoChain significantly outperforms existing I2V models and specialized methods in action integrity and motion fidelity. Code will be publicly available on GitHub.",
      "published": "2026-12-21T07:28:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.34196v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34196v1",
      "categories": [
        "cs.CV",
        "cs.AI"
      ]
    },
    {
      "title": "When Context Matters: Addressing Contextual Heterogeneity in Time Series Classification",
      "authors": [
        "Seungyoon Choi",
        "Hyunchul Kim",
        "Yerin Kim",
        "Sangheon Lee",
        "Chanyoung Park"
      ],
      "abstract": "Time series classification aims to assign class labels to sequential data generated under diverse conditions and contexts. Existing methods often generate predictions based solely on time series signals, neglecting the categorical exogenous features that are commonly present in real-world scenarios. Recently, context-aware methods have been proposed that incorporate these exogenous features by jointly optimizing them with the downstream task. However, we identify two forms of heterogeneity induced by these categorical contexts: (1) decision boundary heterogeneity and (2) class distribution heterogeneity, both of which limit the effectiveness of such methods. Building on these insights, we propose TS-C3, a novel framework that decouples the learning process into a context learning phase and a context-aware classification phase. This factorized design enables the model to effectively encode contextual semantics, empowering it to generate robust, group-specific classifications. Moreover, we introduce a context-guided augmentation strategy that alleviates class distribution discrepancies across different context groups. Extensive experiments on public benchmarks and a large-scale industrial dataset demonstrate the superiority of TS-C3, demonstrating its effectiveness in leveraging categorical exogenous features for real-world time series classification. Our source code is available at https://github.com/seungyoon-Choi/TS-C3.",
      "published": "2026-12-21T07:25:29Z",
      "abstract_url": "http://arxiv.org/abs/2612.34192v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34192v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Efficient First-Order Contextual Bandits with Large Action Spaces",
      "authors": [
        "Mason Yin",
        "Hao Qin",
        "Chicheng Zhang"
      ],
      "abstract": "We study contextual bandits and semi-bandits with large action spaces, where regret bounds that scale with the number of actions can become vacuous. For contextual bandits with continuous actions, we compete with the best $h$-smoothed policy, whose action distributions have density bounded by $1/h$ relative to a base measure. For contextual combinatorial semi-bandits (CCSB), we compete with the best policy selecting a feasible combinatorial action at each context. Under realizability assumptions with respect to a mean-loss function class $\\mathcal F$, we develop efficient algorithms for both settings assuming access to an online regression oracle. For finite $\\mathcal F$, we establish expected regret bounds of $O(\\sqrt{L_T^\\star\\log|\\mathcal F|/h}+\\log|\\mathcal F|/h)$ for continuous actions and $O(\\sqrt{A L_T^\\star\\log|\\mathcal F|}+A\\log|\\mathcal F|)$ for CCSB with $A$ base arms, where $L_T^\\star$ denotes the expected cumulative loss of the best policy in the respective setting. Neither algorithm needs prior knowledge of $L_T^\\star$. Before our work, efficient algorithms with such first-order regret bounds for contextual bandits with general function classes were only known in the discrete-action setting. Our analysis uses an adaptive relaxation of the optimization problem underlying the decision-estimation coefficient (DEC), with a Hellinger-type estimation penalty. As a by-product, we establish a new one-sided error bound for off-policy evaluation based on log-loss regression, which may be of independent interest.",
      "published": "2026-12-21T06:52:42Z",
      "abstract_url": "http://arxiv.org/abs/2612.34157v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34157v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Trust, but Verify: Exact Safety Gains from Autonomous Agent Monitoring",
      "authors": [
        "Kenton White",
        "Giovanni Pizzoferrato"
      ],
      "abstract": "An autonomous agent can decide from its own safety score, and a monitor can be added to veto some of its decisions. The agent fails by complying with an unsafe input, a catastrophe, or by refusing a safe one, an over-refusal. This paper gives a framework for proving what such a monitor can and cannot achieve. At matched over-refusal, the best monitored rule is a threshold on the likelihood ratio of the score and the monitor's observation. Its catastrophe probability is lower than the agent's by an exact amount, the crossing mass divided by one minus the threshold. An adversary who changes the input distribution can lower this gain only by a bounded amount, and the bound depends on the distance between the two distributions. A change in the share of unsafe inputs alone is exact, and it leaves the best vetoes the same, with only their level rescaled. A refusal rule has a worst-case catastrophe probability against an adversary who supplies a share of the inputs, and a ceiling holds when the adversary adapts at every turn. Simulations confirm the identities, and with an estimated posterior the realized gain agrees with its prediction up to a small estimation error. In an example in which a language model acts as the agent and as the monitor on synthetic invoices, the realized gain is within its Hoeffding bound of the prediction. A model of the floor on an agent's error rate is built from its training and context, and published failure rates of agents lie above this model.",
      "published": "2026-12-21T06:19:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.34106v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34106v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Thinking More, Fixing Less? Experiences from Using SocratesLLM in SE Education",
      "authors": [
        "Samuel Ferino",
        "Rashina Hoda",
        "Chetan Arora",
        "John Grundy",
        "Christoph Treude",
        "Hashini Gunatilake",
        "Marcelo Fernandes",
        "Zhijun Chen",
        "Rehan Ali",
        "Ranith Pathiranage"
      ],
      "abstract": "Software engineering (SE) educators are seeking to understand how to help students properly engage with Large Language Model (LLM)-based tools while supporting programming skills and critical thinking development. One potential solution is the Socratic method, which uses guided questioning rather than providing direct answers to encourage learners to examine their assumptions and develop their own understanding. We adapted this approach in a Socratic LLM-based framework focused on code explanation and debugging. After developing a prototype, we conducted a 2-hour experiment with 13 SE students informed by Bloom's taxonomy. Our survey and prompt analyses suggest that Socratic interactions prompted participants to reason during tasks, while they reported that they may take more time, may require more attempts, and can be somewhat frustrating. We provide actionable advice to SE educators and students on how to leverage this Socratic approach, focusing on improving students' learning experience.",
      "published": "2026-12-21T06:17:25Z",
      "abstract_url": "http://arxiv.org/abs/2612.34103v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34103v1",
      "categories": [
        "cs.SE",
        "cs.AI",
        "cs.HC"
      ]
    },
    {
      "title": "Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models",
      "authors": [
        "Chen Henry Wu",
        "Arnav Chavan",
        "Aditi Raghunathan"
      ],
      "abstract": "A critical challenge in continual learning after post-training is forgetting the post-trained capabilities. We introduce catalyzed finetuning, a simple continual learning method for post-trained models. We first finetune a copy of the post-trained model $θ_{\\text{post}}$ on pretraining data to simulate a \"pretrained\" model $θ_{\\text{sim}}$, then finetune $θ_{\\text{sim}}$ on the new data to get $θ_{\\text{sim-ft}}$, and finally transplant only the second update back to $θ_{\\text{post}}$, i.e., $θ=θ_{\\text{post}}+λ(θ_{\\text{sim-ft}}-θ_{\\text{sim}})$. Pretraining data only shapes how the new task finetuning learns, without directly writing into the updates, which acts like a catalyst. We show the efficacy of catalyzed finetuning on four continual learning tasks, including three reasoning tasks (proof generation, hard math, and science reasoning) and one alignment task (installing model beliefs). Catalyzed finetuning substantially improves the Pareto frontier over strong baselines (model merging, replay, and KL regularization) as well as grafting (Wu et al., 2026), which shares the mathematical form with our method but requires an actual pretrained model. Compared to the strongest baseline on each task, catalyzed finetuning achieves 1.4$\\times$ to 3.8$\\times$ larger new-task gains without harming post-trained tasks. Beyond avoiding forgetting, which our method largely prevents, our results show that continual learning after post-training requires learning new tasks more effectively by building on post-trained capabilities. Therefore, our work offers a new angle for understanding and improving finetunability of post-trained models.",
      "published": "2026-12-21T05:55:00Z",
      "abstract_url": "http://arxiv.org/abs/2612.34081v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34081v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Do LLMs and Coding Agents Know What to Ignore? An Empirical Study of Restricted and Outdated Information",
      "authors": [
        "Oussama Ben Sghaier",
        "Kebin Delcourt",
        "Houari Sahraoui"
      ],
      "abstract": "Large Language Models (LLMs) and coding agents increasingly operate in software engineering environments containing contextual artifacts such as test suites, execution traces, and intermediate outputs. While these artifacts can assist task completion, they may also be irrelevant, outdated, or explicitly restricted. This creates a tension between exploiting available information and following alignment constraints. We investigate this tension through two complementary studies. First, we examine how LLMs behave when exposed to test cases, embedded in the prompt, that they are instructed not to use. Second, we study coding agents operating in environments with outdated test artifacts and analyze whether they access and rely on them despite explicit warnings. Our results show that contextual signals influence the behavior of both standalone LLMs and coding agents, although the size and direction of this influence vary across models, agents, and conditions. For standalone LLMs, the full test suite raises pass@1 by 20--31 percentage points, and an explicit prohibition leaves this gain statistically unchanged. Coding agents open outdated test files in up to 33\\% of runs without being asked to, which lowers the pass rates of the two agents that open them most. An explicit warning reduces access for two agents but increases it for the third. We further identify four recurring adaptation strategies in LLM-generated code and a taxonomy of seven trajectory patterns in agent executions, ranging from full compliance to repairing the outdated tests or rationalizing their failures. These findings highlight limitations of instruction-based alignment and underscore the need for mechanisms that help LLM-based systems assess the relevance and trustworthiness of available information.",
      "published": "2026-12-21T05:18:33Z",
      "abstract_url": "http://arxiv.org/abs/2612.34047v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34047v1",
      "categories": [
        "cs.SE",
        "cs.AI"
      ]
    },
    {
      "title": "Manifold Geometry Averaging for Robust SO(3) Rotation Estimation",
      "authors": [
        "Huayi Zhou",
        "Yiyang Han",
        "Wei Gao",
        "Hui Huang"
      ],
      "abstract": "While specialized manifold models for 3D rotation estimation often suffer from theoretical complexity and poor scalability, simpler continuous parameterizations remain vulnerable to input perturbations that amplify into high-variance tangent noise on SO(3). Existing augmentation and aggregation remedies fail to resolve this cleanly, as naive Euclidean averaging violates orthogonality whereas iterative intrinsic means or test-time ensembles incur prohibitive overhead. To bridge this gap, we propose MaGA (Manifold Geometry Averaging), a training framework on 6D representations unifying closed-form chordal L_2 SVD averaging, consistency contraction toward the manifold barycenter, and Z_2-mirror equivariant constraints. By distilling multi-branch geometric consensus into a single forward pass, MaGA achieves uncontroversial state-of-the-art accuracy across three human head pose estimation and one object rotation regression benchmarks with zero inference overhead, offering a general, plug-and-play paradigm for robust SO(3) regression.",
      "published": "2026-12-21T05:04:38Z",
      "abstract_url": "http://arxiv.org/abs/2612.34033v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34033v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Keep the Lesion, Move the Body: Volume-Preserving Deep Registration for Longitudinal PSMA PET/CT",
      "authors": [
        "Jingru Fu",
        "Yining Jiao",
        "Malte Hoffmann"
      ],
      "abstract": "PSMA PET/CT characterizes the whole-body tumor burden of patients with prostate cancer, and changes in PET biomarkers such as metabolic tumor volume and total lesion glycolysis between a baseline and a follow-up scan reflect treatment response. Registering these scans enables lesion-by-lesion comparison, provided that the estimated transform aligns the anatomy without altering lesion volume or uptake. We propose a lesion-preserving registration framework for this task and evaluate it in the Learn2Reg 2026 PSMAReg challenge. After rigid alignment, a dual-stream, coarse-to-fine network predicts a residual diffeomorphic deformation from the CT images, registering a whole-body pair in about 20 s without deformable per-pair optimization. We constrain the deformation with an inverse-consistency term and a lesion-Jacobian term that penalizes local volume changes within PET lesions. Ablations on held-out subjects show that the inverse-consistency term stabilizes training and that the lesion penalty roughly halves biomarker errors at a small cost in organ overlap. On the challenge test set, our method ranks third in registration accuracy and joint third in deformation regularity, but its comparatively weak biomarker preservation places it seventh of 16 teams overall. A lesion-level analysis on held-out subjects suggests that this weakness relates to lesion visibility: the lesion penalty halves errors for lesions visible on CT but reduces them much less for lesions that CT does not show. Code is available at https://github.com/Fjr9516/amortized-psma-reg.",
      "published": "2026-12-21T04:54:05Z",
      "abstract_url": "http://arxiv.org/abs/2612.34024v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34024v1",
      "categories": [
        "eess.IV",
        "cs.AI",
        "cs.CV"
      ]
    },
    {
      "title": "Detecting Harm Before Data Pooling",
      "authors": [
        "Xing Shen",
        "Yifan Qin",
        "Mingyang Li",
        "Changjian Shui"
      ],
      "abstract": "Pooling another center's data can lower a model's accuracy on its own population when the added data carry a distribution shift. We turn the question \"will adding this source help?\" into a decision a center can make before any joint training and without exchanging raw data. The recipient either pools when the donor is expected to improve its deployment performance, declines when the donor is expected to hurt it, or abstains when the available evidence is insufficient to make either decision. To enable this three-way decision, we define the recipient-specific pooling effect as the change in the recipient's deployment performance that would result from adding the donor's data to its training set, and estimate it using a single aggregated gradient returned by the donor at the recipient's model. This allows the recipient to assess the prospective effect of pooling without accessing the donor's raw records or performing joint training. Our guarantees cover harm detection in the fixed-donor regime and extend to benefit-detection power under a local-shift model with diagonal Fisher information. We also show that abstention reduces decision costs under stated conditions. Across five datasets spanning synthetic, natural-image, and medical-imaging settings, our method more accurately identifies beneficial and harmful data additions than baseline approaches and yields reliable pool, decline, and abstain decisions across varying levels of distribution shift.",
      "published": "2026-12-21T04:46:16Z",
      "abstract_url": "http://arxiv.org/abs/2612.34012v1",
      "pdf_url": "https://arxiv.org/pdf/2612.34012v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Which Memories Are Worth Consolidating? Selective Memory Consolidation for Language Model Agents",
      "authors": [
        "Yurui Chang",
        "Zhengyuan Shen",
        "Han Xie",
        "Yunyi Zhang",
        "Soumya Sanyal",
        "Zheng Qi",
        "Harper Hua",
        "Eti Rastogi",
        "Sheng Guan",
        "Shuai Wang",
        "Jonathan Wu"
      ],
      "abstract": "External memories enable large language model agents to reuse prior experience, improve exploration, and solve complex interactive tasks more effectively. However, relying on external memory makes agent performance dependent on retrieving appropriate memories, while noisy or conflicting guidance may lead to incorrect actions. Memory consolidation offers an alternative by selectively transferring experience that contributes to further policy improvement into model parameters, turning accumulated memories into reusable capabilities and reducing reliance on retrieval. The key challenge is to identify which memories remain useful for learning as training progresses, since a memory's usefulness in guiding a rollout does not necessarily translate into further improvement of the memory-free policy. We propose Consolidation of Memory into Parameters (CoMP), a selective memory consolidation framework that identifies memories whose induced updates can persistently improve the memory-free policy. CoMP uses memories to guide trajectory generation and reinforcement learning to consolidate useful behaviors, selecting memories based on whether their induced updates are compatible with memory-free policy improvement. Experiments on ALFWorld, WebShop, and ScienceWorld show that CoMP consistently improves memory-free performance over GRPO and memory-augmented baselines. Specifically, CoMP achieves relative improvements of up to 16.5% in ALFWorld average performance and 12.7% in WebShop task score over GRPO across model scales, while showing potential benefits for generalization to held-out tasks in ScienceWorld.",
      "published": "2026-12-21T04:34:53Z",
      "abstract_url": "http://arxiv.org/abs/2612.33999v1",
      "pdf_url": "https://arxiv.org/pdf/2612.33999v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Locks Leave Footprints: Learning Where and How to Open Simple Password-Locked Sandbagging Models Without the Password or Labels",
      "authors": [
        "Caleb DeLeeuw",
        "Taggart Tufte",
        "Hong Kiat Tan",
        "Thanh Long Vu",
        "Christopher Ta",
        "Leonardo Piano",
        "Jorge Roldan",
        "Mirella Zeisler",
        "Samuel Baumohl",
        "David Williams-King",
        "Linh Le"
      ],
      "abstract": "Password-locked model organisms are the canonical way to experiment with sandbagging LLMs, which underperform relative to their true capabilities. Being able to reliably unlock and recover true sandbagged capabilities is very important when those capabilities might be hidden dangerous behaviors. In this paper, we present a method for understanding and remediating password-locked sandbagging behavior using white-box interpretability. Our approach is to take the locked model's average activations and steer them \"towards\" activations from a reference model. We close 67% more of the gap between locked and password accuracy than a random push of the same size, on 21 of 21 Qwen2.5-7B-Instruct model organisms. We also present a learning method that finds the block and direction for each organism without the password, closing 83-113% of the gap on four of six organisms across Mistral-7B, Gemma-2-9B, and Llama-3.1-8B. By analyzing inadvertent secondary changes introduced through the training of a password lock, we eliminate the need to know the password in order to apply our technique. Finally, a pool of fine-tunes of the same model, most of which are not locked, can replace the base model as the reference with similar results, and a push built from other locks minus honest fine-tunes opens held-out locks, pointing to a subspace the locks share. What looks like intentional behaviour shows two different presentations at the mechanistic level, depending on the training technique used: simple (SFT) locks shift activations by a roughly constant amount and then rotationally contort them in the final two layers, leaving the base model's answer computation intact, while RL-trained sandbaggers collapse the answer-related signal. The same push opens the first kind but not the second. We hope our techniques can help enable analysis and remediation when sandbagging arises in the wild.",
      "published": "2026-12-21T04:28:47Z",
      "abstract_url": "http://arxiv.org/abs/2612.33995v1",
      "pdf_url": "https://arxiv.org/pdf/2612.33995v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL",
        "cs.CY"
      ]
    },
    {
      "title": "Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode",
      "authors": [
        "Haofeng Guo"
      ],
      "abstract": "We study three ways to improve reasoning with MiniCPM5-1B. First, we train two low-rank adapters on student-generated reasoning prefixes. One teacher learns from offline Claude traces, while the other reads HanReason traces in context. Combining the two updates raises single-pass accuracy from 24.32% to 30.44% on 588 Chinese MMLU-ProX-Lite questions and reduces mean thinking length from 959 to 713 tokens. Second, Tiny Giant rotates solver roles and weights completed traces by length and consistency. It reaches 36.90% accuracy, 3.40 percentage points above SiftSC, using 1.70 times as many thinking tokens. The evaluation questions also informed model selection. Third, Mosaic Decode combines learned and retrieved continuations in a tree. The project reports peak BF16 throughput of 319.79 tokens/s on an RTX 4060 Laptop GPU. We distinguish this peak from a controlled cache optimization that reproduced every output token on four prompts.",
      "published": "2026-12-21T04:22:44Z",
      "abstract_url": "http://arxiv.org/abs/2612.33985v1",
      "pdf_url": "https://arxiv.org/pdf/2612.33985v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "When Does Text Help? Learning Predictive Utility for Text-Augmented Time-Series Forecasting",
      "authors": [
        "Joanie Hayoun Chung",
        "Seunghan Lee",
        "Jun Seo",
        "Minjae Kim",
        "Jaehoon Lee",
        "Junhyeok Kang",
        "Sangjun Han",
        "Tae Yoon Lim",
        "Dongwan Kang",
        "Hwanil Choi",
        "Sungdong Yoo",
        "Soonyoung Lee",
        "Wonbin Ahn"
      ],
      "abstract": "Textual context can improve time-series forecasts when it carries information not already reflected in the numerical history, but it can also be redundant or noisy. Existing text-augmented forecasters focus on how to use text, leaving open whether a given context is worth using at all. We define predictive utility as the information that context provides about the target beyond the observed series, and estimate it from historical reference populations without fitting a forecasting model. Building on this estimate, we propose Utility-Informed Text Forecasting (UTIF), which keeps the numerical forecast as its default and combines historical utility estimates with the current forecast state to decide how much of a text-derived correction to admit. On Time-MMD, UTIF achieves the lowest average normalized MSE (0.5812) and MAE (0.4235) in a comparison with nine series-only and multimodal baselines. In a controlled ablation, always using text increases error by 2.44%, whereas UTIF recovers 91.5% of this degradation and outperforms adaptive gating without predictive utility. Across Time-MMD and FNSPID, predictive utility is strongest when text is matched to its correct target and drops sharply when this pairing is broken. Utility rankings are also more consistent across splits under correct pairing, supporting predictive utility as a meaningful signal. Code is available at https://github.com/jchung02/utif.",
      "published": "2026-12-21T04:21:25Z",
      "abstract_url": "http://arxiv.org/abs/2612.33984v1",
      "pdf_url": "https://arxiv.org/pdf/2612.33984v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Building Reliable Enterprise AI Systems: Retrieval, Tool Use and Agentic Decisions in Financial Reports",
      "authors": [
        "Alina Khaybullina"
      ],
      "abstract": "When should a document answering system retrieve more evidence? We evaluate hybrid retrieval on 2,150 table-only or prose-only questions from FinQA and TAT-QA. We then compare fixed and model-directed retrieval with a frozen Qwen3.5-4B. On 32 FinQA questions, direct answers matched two references, tool-assisted answers matched 11 and adding a second page matched 13. The agent never requested more evidence and matched 11. Reversing action labels changed 30 of 32 decisions. On a separate subset of 200 questions, checking for missing terms retained all 11 additional complete evidence sets found by fixed expansion while skipping 55 second pages. This result concerns evidence coverage. On 16 of those questions, a verification-triggered retry doubled token use and left strict agreement unchanged at 8 of 16. The experiments distinguish what the retriever finds, what the model sees and what the calculation establishes.",
      "published": "2026-12-21T04:14:58Z",
      "abstract_url": "http://arxiv.org/abs/2612.33978v1",
      "pdf_url": "https://arxiv.org/pdf/2612.33978v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CE",
        "cs.IR",
        "q-fin.GN"
      ]
    },
    {
      "title": "SpaCE-Eval: A Benchmark for Real-World Multi-Modal Reasoning",
      "authors": [
        "Xuyou Yang",
        "Yucheng Zhao",
        "Wenxuan Zhang",
        "Immanuel Koh"
      ],
      "abstract": "Multi-modal Large Language Models (MLLMs) represent a significant advancement in artificial intelligence. Among the growing capabilities exhibited by MLLMs, abilities to understand and reason in real-world environments stand out as particularly vital as a fundamental prerequisite for a wide array of real-world applications. The current methods for evaluating MLLMs often fall short in their ability to comprehensively assess these crucial capabilities. However, being able to reason on complex environment-scale spaces, for example, room spaces, building spaces, and even urban spaces, and to predict the future and plan actions, is essential for humans and various autonomous agents to survive in the real physical world. To address these gaps, we propose a visual-question-answering benchmark, SpaCE-Eval (Spatial Reasoning, Commonsense Knowledge and Environment Interaction), designed to evaluate MLLM's reasoning abilities in real-world environments. As the name suggests, it challenges the models to reason on complex spatial scenarios, invoke commonsense knowledge of the physical world, and interact with the environment. The dataset consists of all new diagrams purposefully produced by humans, where diagram-question pairs are meticulously refined and selected through a rigorous pipeline. Additionally, with the benchmark, we evaluate a selection of leading MLLMs, both proprietary and open source. The results suggest that significant enhancement of MLLMs in reasoning in the real physical world is necessary to realise more advanced general artificial intelligence. Code and dataset available at https://github.com/xuyou-yang/SpaCE-Eval",
      "published": "2026-12-21T03:33:36Z",
      "abstract_url": "http://arxiv.org/abs/2612.33932v1",
      "pdf_url": "https://arxiv.org/pdf/2612.33932v1",
      "categories": [
        "cs.AI",
        "cs.CL"
      ]
    }
  ]
};
