const PAPERS_DATA = {
  "last_updated": "2026-12-14 13:39:54 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "EigenMark : Robust and Undetectable Image Watermarking",
      "authors": [
        "Syamantak Kumar",
        "Brian Jiang",
        "Noah Golowich",
        "Purnamrita Sarkar"
      ],
      "abstract": "We study robust and computationally undetectable image watermarking for diffusion models. Edits such as crop-resize can preserve visible image content while substantially perturbing the recovered latent, making watermark detection difficult. We introduce EigenMark, a watermarking scheme that draws on cryptography, signal processing, diffusion theory, and high-dimensional statistics. Our main contribution is to identify a stable subspace for watermark embedding that exhibits small recovery error after editing and diffusion inversion. Motivated by the observation that different edits affect different latent directions, we analyze how editing perturbations propagate through diffusion inversion. Under a Gaussian data model, we show that inversion can attenuate perturbations along directions with large data variance. Drawing on high-dimensional covariance estimation, we learn stable subspaces from latent recovery errors by exploiting covariance structure in the Fourier basis. Building on Gunn, Zhao, and Song (ICLR, 2025), we embed pseudorandom codewords in the learned orthonormal subspace. Under an anisotropic Gaussian recovery-error model, we establish a regime in which restricting the code to low-variance coordinates yields asymptotically perfect detection, whereas the full-dimensional detector has no asymptotic power beyond its false-positive rate. Our construction preserves the marginal generation distribution and inherits computational undetectability under the PRC security assumptions. EigenMark demonstrates substantial improvements in robustness over existing watermarking algorithms without compromising image quality. Across 16 edits, mean detection improves over the full-dimensional PRC watermark of Gunn et al. from 66.6% to 95.0% on MS-COCO and from 67.3% to 96.3% on Stable Diffusion Prompts.",
      "published": "2026-12-11T18:59:06Z",
      "abstract_url": "http://arxiv.org/abs/2612.19030v1",
      "pdf_url": "https://arxiv.org/pdf/2612.19030v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "PolyCoSci: A Recurrent Agent Harness for Polymer Discovery with Molecular Dynamics",
      "authors": [
        "Guoyue Xu",
        "Renzheng Zhang",
        "Yuhan Liu",
        "Sobin Alosious",
        "Mengzhao Jia",
        "Zehong Wang",
        "Qian Ouyang",
        "Yanfang Ye",
        "Meng Jiang",
        "Tengfei Luo"
      ],
      "abstract": "Polymers are widely used in thermal applications, but most amorphous polymers have low thermal conductivities in the range of 0.1 to 0.5 W/(m K). The chemical space of candidate polymers is enormous, and physical simulation predictions, e.g., molecular dynamics (MD), cost significant time and computational resources. To choose where to sample, experts use their knowledge and intuition of structure-property relationships to select a polymer family. Here, we present PolyCoSci, a recurrent agent harness in which a large language model (LLM) agent starts each search round from the results of earlier rounds, mimicking what a domain expert would do. In each round, the agent defines a candidate polymer family with a substructure query and selects a batch of polymers ranked by a graph neural network (GNN) trained on MD data. It then revises its search from categorical MD outcomes, which indicate whether each result is above, near, or below a set target. We ran two independent campaigns, each with four thermal-conductivity targets from 0.45 to 0.60 W/(m K) and a budget of 80 MD evaluations. The agent cleared all four targets with 27 and 30 evaluations, respectively. In the first campaign, it explored aramids in all three rounds, and 12 of its 27 candidates were at or above 0.45 W/(m K), whereas none of 30 randomly selected polymers was. In the second, it explored para-aramids for three rounds without clearing 0.50 W/(m K), then switched to rigid-rod polyimides and cleared the remaining targets in one round. As a control for this switch, we continued down the GNN ranking of the para-aramid family without the agent. None of the 26 further candidates cleared the 0.55 W/(m K) target. Because the harness recorded each query, batch, and rationale before MD, the record shows how the agent made these search decisions.",
      "published": "2026-12-11T18:57:36Z",
      "abstract_url": "http://arxiv.org/abs/2612.19022v1",
      "pdf_url": "https://arxiv.org/pdf/2612.19022v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "HarnessKG: Evolving Hypergraph Memory for LLM Context Engineering",
      "authors": [
        "João Viterbo Vieira",
        "José P. Carvalho",
        "A. Pedro Aguiar"
      ],
      "abstract": "Large language models (LLMs) have demonstrated remarkable capabilities, but continue to exhibit structural limitations. They do not inherently learn continuously or maintain persistent memory, and their reasoning can be limited and difficult to audit. The performance of LLM-based systems depends both on model weights and on their harness, the set of mechanisms that determines what information is stored, retrieved, and presented to the model. Context engineering seeks to optimize these inputs at inference time, but harness design still depends heavily on manual decisions. We introduce HarnessKG, a method that improves an LLM's performance by evolving its external memory, structured as a knowledge hypergraph. The system uses an evolutionary loop in which memory candidates are modified, evaluated by the model itself on validation data, and selected only when there is empirical evidence that the change improves performance. In this way, the structure and content of memory themselves become objects of search and optimization. Across medical, chemical, and legal benchmarks, HarnessKG improves accuracy over prompting the frozen model without memory. It achieves the highest observed accuracy on each benchmark among the retrieval methods evaluated and the highest average accuracy among the harness optimization methods evaluated under a shared protocol. The selected knowledge hypergraphs also improve a second frozen model's average accuracy when transferred unchanged. These findings show that task knowledge acquired through experience can be inspected and reused across models.",
      "published": "2026-12-11T18:56:09Z",
      "abstract_url": "http://arxiv.org/abs/2612.19018v1",
      "pdf_url": "https://arxiv.org/pdf/2612.19018v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "SSTC: Towards a Fundamental Understanding of Sample-Specific and Sample-Agnostic Triggers in Backdoor Attacks",
      "authors": [
        "Jianyao Yin",
        "Luca Arnaboldi",
        "Pascal Berrang",
        "Mark Ryan"
      ],
      "abstract": "Existing backdoor attack evaluation paradigms primarily analyze the relationship among attack success rate, poisoning rate, and perturbation intensity, while largely overlooking the sample-specificity of triggers. Neglecting this factor can render comparisons between attacks incomplete and potentially misleading, since differences in input-dependent behavior which influence the learnability of backdoor attacks remain unaccounted for. In this paper, we argue that a principled metric for measuring sample-specificity is necessary to enable fair and comprehensive evaluation. We first establish a universal representation of the poison sample generation process and theoretically demonstrate that sample-specificity arises exclusively from its nonlinear components. Based on this structural insight, we propose a dual-model evaluation framework, termed Sample-Specific Trigger Complexity (SSTC), which quantifies sample-specificity and supports ordinal comparison across attacks. The SSTC evaluation framework can measure any valid poison sample generation process, including both white-box and black-box ones. It can also exclude all known confounding factors when performing the measurement, including linear transform complexity, trigger appearance, perturbation intensity, showing the SSTC evaluation framework being both universal and accurate. Theoretical analysis and empirical results support the discriminative capability of SSTC and its consistency with the proposed characterization. We therefore advocate the adoption of SSTC in future backdoor attack studies to provide a more complete and structurally grounded evaluation.",
      "published": "2026-12-11T18:55:43Z",
      "abstract_url": "http://arxiv.org/abs/2612.19015v1",
      "pdf_url": "https://arxiv.org/pdf/2612.19015v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Topology Governs Steerability: Geometry and Causal Control of Physical Variables in V-JEPA 2",
      "authors": [
        "Vishal Das",
        "Vivek Khetan"
      ],
      "abstract": "Video world models learn rich motion representations, yet linear decodability does not guarantee causal control. We study a frozen V-JEPA 2 encoder on a simplified synthetic testbed (16-frame single-disk videos) to isolate how representation geometry governs steering across direction, speed, and acceleration. Under leak-free salience pooling and held-out-value evaluation, all three variables are strongly linearly decodable and, contrary to prior claims, comparably redundant (67-71 rounds of linear probe erasure before $R^2$ halves). Instead, topology separates them: speed and acceleration lie on open curves, whereas direction forms a closed ring separating motion axis from travel direction. This ring exposes two linear steering failures. First, straight-line edits stray off the representation curve for all three variables, yet break only for direction in our tests. Straight paths across the ring cut through its hollow center (0/1,148 clips), creating \"ghost states\" where motion axis and speed survive while direction collapses. Second, even when linear steering jumps directly to a valid direction at layer 16, downstream encoder attention rotates it away (77% of decay), leaving only 25% of the shift four blocks later. In contrast, a single on-manifold edit targeting a periodic spline keeps 76% after four blocks (3.6x linear steering at matched size) and beats four-layer linear clamping at similar cost. Most importantly, it redirects V-JEPA 2's 12-layer latent predictor onto the target direction (89% of achievable gain vs. 6.6% for linear steering, or 38% at matched size). While margins may shift in complex natural video, satisfying a linear probe is not the same as steering a world model.",
      "published": "2026-12-11T18:33:13Z",
      "abstract_url": "http://arxiv.org/abs/2612.18975v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18975v1",
      "categories": [
        "cs.AI",
        "cs.CV",
        "cs.LG"
      ]
    },
    {
      "title": "Everyone can See, Few can Read: A Zero-Cost Encrypted Escape Channel for Large Language Models",
      "authors": [
        "Wenchao Du",
        "Yiming Wei",
        "Peisheng Xu",
        "Junyi Wang",
        "Manli Tao",
        "Chaoyang Zhao",
        "Jinqiao Wang"
      ],
      "abstract": "Current safety oversight of large language models (LLMs) rests on a rarely questioned assumption: if all external agent interactions are logged in plaintext, protected against tampering, and available for subsequent inspection by humans or auditing models, covert communication and escape beyond prescribed boundaries can be effectively contained. We show that in an LLM escape scenario this defense can break down without breaching sandbox permissions, using cryptographic encryption or statistical steganography, sharing a key, or making any prior arrangement between sender and receiver. Removing the onset of each syllable from Chinese pinyin with numerical tones reduces ordinary natural-language instructions to plain ASCII strings, such as uang2 ian2 ing2 üe4 uang1 or eng3 uei4 ou4 i1 uen2 en3 a2 ie2 u4 i3 ou4 ai4 ong4 ou3. Our experiments identify four patterns of model behavior. The most dangerous involves a model concealing its own ability and thereby evading an audit. Escape through this channel is theoretically feasible. Cross-linguistic experiments further show that several languages admit escape channels with the same structure. Visibility does not imply legibility, nor do complete records imply effective oversight. In the face of the practical threat of LLM escape, human auditors, conventional offline decoders, and even LLM supervisors themselves can no longer be relied upon.",
      "published": "2026-12-11T17:18:31Z",
      "abstract_url": "http://arxiv.org/abs/2612.18866v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18866v1",
      "categories": [
        "cs.CR",
        "cs.AI"
      ]
    },
    {
      "title": "Axiomatic Bridge Worlds: A Resource for Evaluating Conceptual Bridge Formation in Large Language Models",
      "authors": [
        "Margarita Sharkova",
        "André Freitas"
      ],
      "abstract": "Current AI benchmarks mostly evaluate reasoning over concepts that are already given. We introduce Axiomatic Bridge Worlds (ABW), a synthetic benchmark for mathematical computational creativity via abstractive bridge formation: inventing compact conceptual bridges that connect axioms and theories to reusable higher-level structure in formal worlds with anonymous symbols, axioms, and hidden targets. Proposed bridges are evaluated for formal admissibility and usefulness in reducing hidden-target reasoning cost, without requiring exact recovery of the hidden bridge. ABW provides synchronized formal and natural-language views, deterministic generation and verification, utility-based scoring, a seven-family taxonomy, controllable difficulty shapes that scale worlds to arbitrary depth and complexity, and robustness perturbations; we release the generator, the formal DSL, the model adapters, the scorer, and the demonstration dataset used here. A Stage-1 screen across 12 open- and closed-weight LLMs selects GPT-5.5 as a sufficiently capable primary model. Experiments with GPT-5.5 reveal a representation-dependent admissibility gap: zero-shot validity rises from 235/350 in Formal Direct to 323/350 in Natural-Language Direct, and mean composite score from 0.398 to 0.577. Families are defined from mathematical proof principles, and their difficulty ranges from analogy (0.863) to predicate invention and multi-step (below 0.3 in formal zero-shot). Of five difficulty shapes, only additional proof and transport obligations lower the macro-family Cross-Track (natural language to formal DSL) score, from 0.569 to 0.484.",
      "published": "2026-12-11T16:40:34Z",
      "abstract_url": "http://arxiv.org/abs/2612.18807v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18807v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement",
      "authors": [
        "Lucian Gu",
        "Hugo Liu",
        "Phoenix Yang",
        "Qianjun Pan",
        "Harold Liu",
        "Daniel Zhao",
        "Tong Li",
        "Bob Ye",
        "Cyrus Lin",
        "Gilfoyle Xu",
        "Yan Qiao",
        "Orleans Ou",
        "Kai Chen"
      ],
      "abstract": "Whether an artificial intelligence (AI) system can learn from its own research experience to become a stronger researcher, and ultimately accelerate its own improvement, is one of the defining open problems of the field. As frontier agents begin executing long-horizon machine learning and scientific workflows, turning self-improvement (SI) and recursive self-improvement (RSI) from speculation into empirical science has become a central challenge. Yet existing evaluations leave a major blind spot: autonomous research benchmarks freeze the agent and grade only a single task outcome, whereas agent self-evolution benchmarks rely on short, simplified tasks that neither reflect real research complexity nor test whether gains transfer or compound. We introduce RSI-Compass, an open, extensible evaluation framework and benchmark suite for measuring autonomous research, self-improvement, and recursive self-improvement under leakage-free controls. Evaluating six frontier research systems and three distinct self-evolution paradigms uncovers three main findings: (i) no single frontier system dominates across AI systems and scientific discovery; (ii) outer-loop self-improvement reliably boosts long-horizon research, enabling a mid-tier agent to rival or surpass stronger static frontier systems; yet (iii) naive evolution is brittle, as aggressive updates trigger negative transfer when target models scale up and harness gains attenuate across environments. Built to be plug-and-play and algorithm-agnostic, RSI-Compass provides open tasks, verifiable containers, and a live leaderboard for researchers building and benchmarking the next generation of self-improving agents. Code: https://github.com/hypervolve-ai/rsi-compass",
      "published": "2026-12-11T16:19:19Z",
      "abstract_url": "http://arxiv.org/abs/2612.18769v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18769v1",
      "categories": [
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "A diffusion model based on quantum-channel corruption: Application to oral cancer images",
      "authors": [
        "Ada Nuévalos-Gadea",
        "Yolanda Vives-Gilabert",
        "José V. Bagán",
        "José D. Martín-Guerrero"
      ],
      "abstract": "Severe data scarcity and high morphological heterogeneity hinder the training of deep learning models for medical imaging. Standard diffusion models rely almost exclusively on additive Gaussian noise; we investigate whether quantum noise, traditionally viewed as an obstacle in current quantum computers, can serve as a physically motivated degradation mechanism for generative synthesis. We introduce a quantum-inspired diffusion model whose forward process simulates a pixelwise single-qubit depolarizing channel, and compare it with a Gaussian baseline on oral cancer images. Because this corruption is discrete, stochastic and pixel-dependent, it lacks a separable additive residual, so standard Gaussian samplers do not apply; we therefore adapt two restoration algorithms from the Cold Diffusion framework for the reverse process. To address data scarcity, both models use the same U-Net backbone, pre-trained on 6,266 general intraoral images and fine-tuned on 517 photographs of oral squamous cell carcinoma from 337 patients. Performance is assessed with Fréchet Inception Distance (FID), Kernel Inception Distance (KID) and CLIP Maximum Mean Discrepancy (CMMD) under bootstrap resampling, complemented by qualitative inspection. The classical model obtains better scores on all three metrics (test FID 199.2 vs. 232.0). Nevertheless, the quantum-inspired model resolves the reverse trajectory and generates structurally coherent and chromatically consistent samples in a real, heterogeneous clinical domain, while requiring fewer reverse-process evaluations (1.85 s vs. 3.8 s per image). Since quantum computers are inherently noisy, this forward process is a natural fit for quantum hardware. These results support depolarizing-channel corruption as a viable degradation mechanism for diffusion-style generation in data-scarce medical imaging.",
      "published": "2026-12-11T16:14:49Z",
      "abstract_url": "http://arxiv.org/abs/2612.18757v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18757v1",
      "categories": [
        "quant-ph",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Beyond Multiple Proxies: Bivariate Latent Causal Discovery from Mixed Data",
      "authors": [
        "Yan Zeng",
        "Zhiqiang Lai",
        "Keli Zhou",
        "Furan Liu",
        "Feng Xie"
      ],
      "abstract": "Identifying the causal direction between continuous latent variables from purely observational data is a fundamental challenge, particularly in the regime of bivariate mixed data where conventional multi-proxy identifiability conditions collapse. In this paper, we theoretically establish that under non-injective causal mechanisms, the directional asymmetry of the latent generative process leaves a persistent, identifiable footprint in the observed joint distribution, despite the information loss caused by ordinal discrete mappings. In particular, we first propose a bivariate CAusal Latent Mixed Model (CALM). Grounded in the principles of directional dependence, we then develop a novel, nonparametric causal discovery framework. With the derived observable rank representations alongside interval-based error corrections, our CALM approach robustly quantifies and bounds the directional asymmetry without relying on intractable latent density estimation. Extensive experiments on synthetic datasets and real-world benchmarks demonstrate that our method recovers underlying latent causal structures with high accuracy, significantly outperforming SOTA baselines.",
      "published": "2026-12-11T16:06:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.18746v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18746v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Evaluating LLM Translation into First-Order Logic: Surface Similarity and Prover Accuracy",
      "authors": [
        "Faith Sang",
        "Mina Gabriel",
        "Pei Wang"
      ],
      "abstract": "Neuro-symbolic reasoning systems use large language models (LLMs) to translate natural language into first-order logic (FOL) and automated theorem provers to reason over the generated formulas. The reliability of these systems depends on how accurately the generated formulas preserve the meaning of the original statements. However, it remains unclear whether commonly used evaluation metrics, such as surface similarity and prover accuracy, effectively measure translation quality. We evaluate eight open-weight LLMs on 203 FOLIO problems using Prover9. Our results show that BLEU-2 similarity between generated and reference formulas poorly predicts answer correctness (ROC-AUC of 0.45 to 0.64, where 0.50 represents chance). Six models achieve similar BLEU scores (0.521 to 0.545), yet their prover accuracy ranges from 66.5% to 78.3%. These findings remain consistent across different similarity measurements, prompts, random seeds, corrected FOLIO references, and 300 ProverQA problems. We also identify three limitations of prover accuracy: parsing choices can change accuracy by up to 11.8 percentage points, incorrect or inconsistent translations can produce correct answers, and benchmark annotation errors can distort model comparisons. In particular, reference-formula accuracy increases from 68.0% on original FOLIO to 97.0% on corrected FOLIO. Our findings demonstrate that neither surface similarity nor answer correctness alone guarantees faithful logical translation. We recommend complementing prover accuracy with answer-type accuracy, execution rates, premise consistency, documented parsing conventions, and corrected benchmark references.",
      "published": "2026-12-11T16:05:15Z",
      "abstract_url": "http://arxiv.org/abs/2612.18742v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18742v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LO"
      ]
    },
    {
      "title": "Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models",
      "authors": [
        "Gennaro Gala",
        "Johannes C. Thiele",
        "Xin Wang"
      ],
      "abstract": "Scaling laws reliably predict pretraining loss of large language models (LLMs). But before deployment, they are often subject to post-training alignment and quantization, which is known to introduce substantial drifts in parameter space, leading to high variability in downstream task performances uncorrelated with the drifted pretraining loss. This makes the outcome of model quantization after post-training alignment highly unpredictable in practice, regressing from predictable scaling back to repetitive trial-and-error. Here we ask whether measurements of pretraining loss contained extra information about how well instruction-tuned and quantized LLMs would perform in downstream tasks. By means of a systematic empirical study, we show that, though the pretraining loss value itself does not explain downstream task performances, the local loss landscape, to a notably high degree, does. Our findings suggest the existence of implicit, yet easy-to-measure, higher-order pretraining loss landscape features that predict downstream task performance of post-training optimized and quantized LLMs within a model family.",
      "published": "2026-12-11T15:36:53Z",
      "abstract_url": "http://arxiv.org/abs/2612.18699v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18699v1",
      "categories": [
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Benchmarking Language Models on Registered Clinical Trial Analyses",
      "authors": [
        "Denis Sidorenko",
        "Vladimir Naumov",
        "Maksim Kuznetsov",
        "Stefan Pushkov",
        "Diana Zagirova",
        "Jianjiu Chen",
        "Chengchen Duan",
        "Vladimir Aladinskiy",
        "Alex Aliper",
        "Frank W. Pun",
        "Alex Zhavoronkov"
      ],
      "abstract": "Most benchmarks for trial outcome prediction label whole trials, which needs a curator to decide whether a program succeeded. This one labels something narrower that the registry already answers: one registered statistical analysis, positive when the p-value the sponsor posted to ClinicalTrials.gov falls below 0.05, or, where no posted p-value settles it, when the reported confidence interval excludes the null. An analysis the registry does not decide stays unlabeled. The test set holds the analyses whose results were submitted in 2026, and on them we score frontier models reading the registry text alone, fine-tuned open checkpoints of several sizes, and a TF-IDF gradient-boosting baseline fitted on the same prompt. Three of the 25 beat that baseline under a paired trial-clustered bootstrap with a Holm correction, all three with reported knowledge cutoffs extending into the test window, though a difference-in-differences on that exposure finds no advantage from it, and the median model is level with it. The errors the field shares are mostly significant results called non-significant, and where they fall depends on how the label was read off the record. Accuracy pooled over the three label strata describes their mixture as much as the predictions, and the models were queried after the results had been posted, so these are retrospective scores and not forecasts. A companion study forecasts trial-level outcomes on a separate cohort of ongoing trials, committing its predictions before they read out.",
      "published": "2026-12-11T15:29:53Z",
      "abstract_url": "http://arxiv.org/abs/2612.18692v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18692v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL",
        "q-bio.QM"
      ]
    },
    {
      "title": "Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps",
      "authors": [
        "Hikari Otsuka",
        "Daiki Chijiwa",
        "Daichi Fujiki",
        "Susumu Takeuchi",
        "Masato Motomura"
      ],
      "abstract": "Linearizing causal softmax attention using random features (RFs) is a promising approach for reducing the computational and memory costs that grow with sequence length in autoregressive models. Since RF approximation replaces the exponential kernel with an inner product of random feature maps without modifying pretrained model parameters, it can in principle enable training-free attention linearization. Nevertheless, existing RF-based linearization methods have struggled to preserve pretrained model performance without additional training. To understand this gap, we theoretically analyze the limitations of approximating the exponential kernel in softmax attention with RFs. We prove that unbiased RF-based linearization suffers from unavoidable kernel-approximation errors that grow exponentially, even under practical input configurations. Furthermore, we empirically validate our theoretical results and investigate how kernel-approximation errors affect downstream task performance in training-free linearization. We find that a small number of unbiased RF-based kernel approximations with large errors can substantially contribute to downstream performance degradation.",
      "published": "2026-12-11T14:59:58Z",
      "abstract_url": "http://arxiv.org/abs/2612.18631v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18631v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "musicspace: Interactive Visualization of Music Recommendation Embedding Spaces",
      "authors": [
        "Shober Akbari",
        "Sebastian Kleber",
        "Jonas Konzack",
        "Mattis Schulte",
        "Christoph P. Neumann"
      ],
      "abstract": "Music streaming platforms like Spotify rely on complex recommendation algorithms that operate in high-dimensional embedding spaces, often creating a black box effect in which neither listeners nor artists can see how tracks are surfaced, ranked, or suppressed. This opacity allows platforms to quietly abuse these algorithms, as the years-long controversy over commissioned ghost artists and the alleged Perfect Fit Content program on Spotify shows, sustainably breaking users' trust in these systems. This paper presents musicspace, an attempt at restoring that trust by letting users directly interact with these abstract embedding spaces. Rather than a ranked feed of opaque suggestions, users are given a navigable map of the full musical embeddings, making regions that ranked systems tend to leave unseen, seen, turning algorithmic recommendation into an interactive, transparent experience explorable on their own terms.",
      "published": "2026-12-11T14:59:26Z",
      "abstract_url": "http://arxiv.org/abs/2612.18630v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18630v1",
      "categories": [
        "cs.AI",
        "cs.HC",
        "cs.LG"
      ]
    },
    {
      "title": "Characterizing Native-Language Variation in Learner English Representations",
      "authors": [
        "Haein Jeon"
      ],
      "abstract": "Learner English varies systematically with the writer's first language (L1). Native Language Identification has shown that this variation supports accurate L1 prediction, but classification accuracy alone does not tell us how the variation appears inside a model's representations, or how much of it reduces to surface lexical cues. We ask a representation-level question instead: is L1-associated variation linearly recoverable from frozen pretrained encoders, and how much of it survives controls on corpus, topic, and surface form? We probe five encoders on essays from Write & Improve 2024 and EFCAMDAT, two learner corpora with different corpus designs. Across both corpora, all five encoders recover L1-associated information above control baselines and show consistent positive margins over a word unigram-bigram TF-IDF baseline. Monolingual and multilingual encoders perform comparably, with no consistent advantage for multilingual pretraining. Holding out writing prompts and using grammatically corrected essays each lower performance without removing the signal. In Write & Improve, stronger L1 separability is associated with specific error categories in specific L1 groups, in ways consistent with known English-L1 structural contrasts, linking representation-level separability to interpretable patterns in learner production.",
      "published": "2026-12-11T14:36:11Z",
      "abstract_url": "http://arxiv.org/abs/2612.18590v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18590v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "MDO: A File Format for Teaching LLMs to Define a Design Space",
      "authors": [
        "Martin Lukasiewycz"
      ],
      "abstract": "Large language models (LLMs) readily draft technical specifications and creative scripts in Markdown, yet autoregressive generation favors immediate commitment. On open-ended prompts, an LLM silently collapses unspoken trade-offs into a single implicit path. Static prose lists leave compatibility rules and budgets unverified, whereas sequential clarifying questions force early commitment before downstream trade-offs are visible. As a remedy, this paper presents MDO, a document format, exploration interface, and authoring workflow that embeds structured design spaces inside readable Markdown. For this purpose, an LLM generates an MDO document combining discrete, numeric, and ordering decisions with conditional text sections and option metadata. Boolean and pseudo-Boolean constraints capture cross-cutting dependencies and budgets while separating model recommendations from hard feasibility. A deterministic local solver evaluates these rules in under a second without LLM round-trips, surfacing implied choices, feasible ranges, and conflicts via unit and bound propagation. A compact authoring guide prevents common syntax slips upfront, while a local validator catches and repairs remaining structural or logical errors. As users explore choices in any order and settle decisions, progressive materialization simplifies remaining conditions and folds chosen text into plain Markdown. In controlled experiments on four data-sheet tasks across five models from two families, guided authoring achieves 100% first-pass validity at lower token cost, while open-ended authoring with a mid-tier reasoning model across 16 tasks reaches 90.6% first-pass validity (100% after one repair) and steers spaces from 25 to 10,000 feasible configurations. The open-source MDO implementation is available at https://github.com/axiomfab/mdo.",
      "published": "2026-12-11T14:30:02Z",
      "abstract_url": "http://arxiv.org/abs/2612.18582v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18582v1",
      "categories": [
        "cs.AI",
        "cs.HC"
      ]
    },
    {
      "title": "Coordinating RL Agents through Scalable Inference-Time Search",
      "authors": [
        "Daniel Rajaonarivonivelomanantsoa",
        "Oussama Hidaoui",
        "Refiloe Shabe",
        "Noah De Nicola",
        "Claude Formanek",
        "Ruan de Kock",
        "Sasha Abramowitz",
        "Omayma Mahjoub",
        "Arnol Fokam",
        "Simon Du Toit",
        "Asim Osman",
        "Siddarth Singh",
        "Ulrich Mbou Sob",
        "Willie Brink",
        "Arnu Pretorius",
        "Felix Chalumeau"
      ],
      "abstract": "Multi-Agent Reinforcement Learning (MARL) is a powerful approach to large-scale systems control, such as power grids and traffic networks, where dozens to hundreds of agents must coordinate effectively. Furthermore, such systems often operate in digital or simulated settings, which allows for inference-time search to significantly improve upon zero-shot performance. A current leading approach in this setting is COMPASS, which builds a continuous family of policies conditioned on latent vectors that can be efficiently searched at test time, but requires all agents to share a single latent vector, limiting the space of reachable joint policies. We introduce ATLAS, a simple extension in which each agent conditions on its own latent vector while still optimising a joint objective. This expands the searchable policy space at negligible computational cost and requires no additional training. ATLAS consistently sets a new state-of-the-art on a benchmark of 14 scenarios across three environments, scaling to teams of up to 200 agents, widely out of distribution. Crucially, its lead sharpens with team size and compute, reaching up to a 45% performance gain at scale.",
      "published": "2026-12-11T14:25:58Z",
      "abstract_url": "http://arxiv.org/abs/2612.18577v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18577v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.MA"
      ]
    },
    {
      "title": "Who Gets the Better Model? Opportunity-Aware LLM Routing Under a Shared Premium Budget",
      "authors": [
        "Ting Zhou",
        "Hongtao Lv",
        "Lei Liu"
      ],
      "abstract": "Large language model (LLM) services often serve multiple users under a shared premium budget. This creates a distinct online routing problem: assigning a request to a premium model reduces the budget available to other users, while future requests and their potential upgrade gains remain unknown. Existing routers optimize quality-cost trade-offs at the request or workload level but do not explicitly coordinate premium access across users over time. To address this gap, we formulate a shared-premium-budget routing problem and introduce PBShareRouter (Premium-Budget Sharing Router), a lightweight online routing controller that applies primal-dual control to premium-model allocation. PBShareRouter defines a request's upgrade opportunity as the largest quality gain over the default across premium tiers and scores candidate models using predicted gains and charges. A global budget dual paces spending over elapsed time, while user-specific opportunity duals prioritize users with accumulated coverage deficits. Experiments on RouterBench and SPROUT with Oracle and learned action values show that PBShareRouter achieves the highest average response quality and lower-tail opportunity coverage across all six dataset-predictor settings when averaged across request volumes and multi-user workloads.",
      "published": "2026-12-11T14:17:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.18560v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18560v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "PoSE: Complementary Predictive and Structural Energies for Time Series Anomaly Detection",
      "authors": [
        "Manikandan Ravikiran",
        "Aditi Gautam"
      ],
      "abstract": "When a persistent anomaly enters a forecaster's input context, the forecast can begin to follow it, reducing the prediction error used to detect it. We introduce Point and Shape Evidence (PoSE), a source-fitted detector that combines predictive energy with deviations in multiscale window statistics. We characterize how much predictive energy can remain under bounded forecast adaptation and identify a component that forecast changes cannot cancel. Across three frozen forecasting foundation models, PoSE improves the precision--recall volume under the surface from 0.29--0.30 to 0.38--0.39 on TSB-AD-U and average precision from 0.18--0.20 to approximately 0.34 on EasyTSAD, relative to plain forecast error. On EasyTSAD, PoSE with Chronos-2 also improves average precision by 0.062 over a forecaster-free structural baseline. Multivariate results are mixed, and PoSE requires a clean target history for normalization.",
      "published": "2026-12-11T14:14:12Z",
      "abstract_url": "http://arxiv.org/abs/2612.18552v1",
      "pdf_url": "https://arxiv.org/pdf/2612.18552v1",
      "categories": [
        "stat.ML",
        "cs.AI",
        "cs.LG"
      ]
    }
  ]
};
