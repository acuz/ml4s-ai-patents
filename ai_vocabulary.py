"""AI vocabulary for filtering semiconductor / chip patents.

Matching rules (applied in filter_granted_patents_2016_25.ipynb):
- terms are matched case-insensitively with word boundaries;
- a space or hyphen in a term matches any run of spaces/hyphens ("machine-learning");
- a plural is optional on the last word ("neural networks", "memories");
- the longest term wins: a term nested inside a longer match is not counted, while a term
  that extends past it is ("machine learning-based placement" -> both terms);
- ACRONYMS are matched case-sensitively, after removing the ACRONYM_FALSE_CONTEXTS;
- AMBIGUOUS terms are excluded by default (INCLUDE_AMBIGUOUS in the notebook).

Deliberately left out because of false positives in semiconductor patents:
- "GAN" (gallium nitride, GaN)               -> "generative adversarial network"
- bare "diffusion" / "diffusion model" (dopant and process diffusion models)
                                             -> "denoising diffusion", "diffusion probabilistic model"
- bare "transformer" (electrical / on-chip transformers)
                                             -> "vision transformer", "transformer neural network", "self-attention"
- acronyms ML (match/metal line), SVM (space vector modulation), GPT (GUID partition table),
  TPU (thermoplastic polyurethane), MAC (multiply-accumulate, media access control)
- bare "neural" (neural implants and probes)
- "AI" for aluminium "Al" / chemical labels, "NPU" for network processing unit -> ACRONYM_FALSE_CONTEXTS
- "MLP" (mold/microlens pattern, micro leadframe package) and bare "inference" (typo for "interference")
- "face/facial/image/gesture recognition": in chip patents they mostly name a sensor
  module or classical image processing (wafer handling)                     -> AMBIGUOUS
"""

VOCABULARY = {
    "general": [
        "artificial intelligence",
        "machine learning",
        "machine learned",
        "machine learning model",
        "deep learning",
        "neural network",
        "neural net",
        "artificial neural network",
        "deep neural network",
        "trained model",
        "learned model",
        "learning model",
        "learning algorithm",
        "trained neural network",
        "inference engine",
        "cognitive computing",
        "computational intelligence",
        "statistical learning",
        "representation learning",
        "end-to-end learning",
        "foundation model",
        "generative model",
        "machine intelligence",
        "mechanical learning",  # literal translation of "machine learning" (JP/CN applicants)
        "self-learning",
        "trained network",
        "learned network",
        "prediction model",
        "inference model",
        # bare "inference" is often a typo for "interference" or plain "reasoning" in descriptions
        "inference operation",
        "inference task",
        "inference workload",
        "inference result",
        "inference process",
        "inference processing",
        "inference unit",
        "inference mode",
        "inference phase",
        "model inference",
        # training data; "teacher data" is the usual translation in JP applications
        "training data",
        "training dataset",
        "training set",
        "training image",
        "learning data",
        "teacher data",
        "labeled data",
        "labelled data",
        "pre-trained",
        "pretrained",
        # bare forms: in titles and abstracts of chip patents they almost always mean machine learning
        # (checked on the 2024 sample); terms such as "machine learning" still win when longer
        "learning",
        "learn",
        "learned",
    ],
    "methods": [
        # learning paradigms
        "supervised learning",
        "unsupervised learning",
        "semi-supervised learning",
        "self-supervised learning",
        "weakly supervised learning",
        "reinforcement learning",
        "deep reinforcement learning",
        "federated learning",
        "transfer learning",
        "active learning",
        "incremental learning",
        "continual learning",
        "meta-learning",
        "few-shot learning",
        "zero-shot learning",
        "contrastive learning",
        "ensemble learning",
        "q-learning",
        "deep q-network",
        "markov decision process",
        "policy gradient",
        # neural architectures
        "convolutional neural network",
        "recurrent neural network",
        "graph neural network",
        "feedforward neural network",
        "feed-forward neural network",
        "binary neural network",
        "long short-term memory",
        "gated recurrent unit",
        "autoencoder",
        "auto-encoder",
        "variational autoencoder",
        "generative adversarial network",
        "self-attention",
        "multi-head attention",
        "attention mechanism",
        "vision transformer",
        "transformer neural network",
        "transformer-based neural network",
        "transformer-based language model",
        "generative pre-trained transformer",
        "large language model",
        "language model",
        "vision-language model",
        "denoising diffusion",
        "diffusion probabilistic model",
        "latent diffusion model",
        "score-based generative model",
        "perceptron",
        "multilayer perceptron",
        "multi-layer perceptron",
        "restricted boltzmann machine",
        "boltzmann machine",
        "hopfield network",
        "deep belief network",
        "extreme learning machine",
        "echo state network",
        "reservoir computing",
        "reservoir computer",
        "hyperdimensional computing",
        # classical machine learning
        "support vector machine",
        "support vector regression",
        "random forest",
        "decision tree",
        "gradient boosting",
        "gradient boosted tree",
        "xgboost",
        "adaboost",
        "k-nearest neighbor",
        "k-nearest neighbour",
        "nearest neighbor classifier",
        "k-means clustering",
        "naive bayes",
        "bayesian network",
        "hidden markov model",
        "gaussian process regression",
        "predictive model",  # moved from AMBIGUOUS: in titles/abstracts mostly models trained on data
        "regression tree",
        "bayesian model",
        "bayesian inference",
        "trained classifier",
        # training and network components
        "backpropagation",
        "back-propagation",
        "gradient descent",
        "stochastic gradient descent",
        "activation function",
        "rectified linear unit",
        "relu",
        "softmax",
        "convolutional layer",
        "fully connected layer",
        "pooling layer",
        "batch normalization",
        "hyperparameter",
        "neural architecture search",
        "knowledge distillation",
        # evolutionary computation and knowledge representation
        "genetic algorithm",
        "evolutionary algorithm",
        "genetic programming",
        "particle swarm optimization",
        "ant colony optimization",
        "expert system",
        "knowledge graph",
    ],
    "applications": [
        "computer vision",
        "pattern recognition",  # moved from AMBIGUOUS: in titles/abstracts mostly trained recognition algorithms
        "activity recognition",
        "emotion recognition",
        "image classification",
        "semantic segmentation",
        "instance segmentation",
        "scene understanding",
        "speech recognition",
        "speaker recognition",
        "keyword spotting",
        "natural language processing",
        "natural language understanding",
        "natural language generation",
        "machine translation",
        "sentiment analysis",
        "optical character recognition",
        "handwriting recognition",
        "recommender system",
        "recommendation system",
        "chatbot",
        "virtual assistant",
        "voice assistant",
        "intelligent assistant",
    ],
    "hardware": [
        "neural processing unit",
        "neural processor",
        "neural network processor",
        "neural network accelerator",
        "neural network engine",
        "neural network chip",
        "neural network circuit",
        "neural network hardware",
        "neural engine",
        "deep learning accelerator",
        "deep learning processor",
        "machine learning accelerator",
        "machine learning processor",
        "artificial intelligence accelerator",
        "artificial intelligence processor",
        "artificial intelligence chip",
        "ai accelerator",
        "ai processor",
        "ai chip",
        "ai engine",
        "inference accelerator",
        "inference chip",
        "tensor processing unit",
        "tensor processor",
        "tensor core",
        "resistive processing unit",
        "neuromorphic",
        "spiking neural network",
        "spiking neuron",
        "artificial neuron",
        "neuron circuit",
        "integrate-and-fire",
        "artificial synapse",
        "electronic synapse",
        "synaptic weight",
        "synaptic device",
        "synaptic transistor",
        "synaptic element",
        "synaptic array",
        "synaptic memory",
        "synaptic cell",
        "synapse device",
        "synapse array",
        "synapse circuit",
        "synapse element",
        "synapse cell",
        # bare "synaptic" is neuromorphic in these patents; bare "synapse" is also a product name
        # in descriptions (Horiba "Synapse" CCD detector, SPTS "Synapse" etch system)
        "synaptic",
        "neuron device",
        "neuron element",
        "neuron layer",
        "synaptic plasticity",
        "short-term plasticity",
        "long-term potentiation",
        "long-term depression",
        "spike-timing-dependent plasticity",
    ],
    "chip_design_manufacturing": [
        # "learning-based X" also catches "machine/deep/reinforcement learning-based X"
        "learning-based placement",
        "learning-based routing",
        "learning-based floorplanning",
        "learning-based layout",
        "learning-based optical proximity correction",
        "learning-based opc",
        "learning-based lithography",
        "learning-based hotspot detection",
        "learning-based mask synthesis",
        "learning-based defect detection",
        "learning-based defect inspection",
        "learning-based defect classification",
        "learning-based inspection",
        "learning-based metrology",
        "learning-based virtual metrology",
        "learning-based process control",
        "learning-based yield prediction",
        "machine learning opc",
        "machine learning optical proximity correction",
        "neural network opc",
        "deep learning opc",
        "deep learning lithography",
        "machine learning lithography",
        "deep learning defect inspection",
        "deep learning defect detection",
        "deep learning defect classification",
        "machine learning defect classification",
        "neural network defect classification",
        "wafer map classification",
        "lithography hotspot detection",
    ],
}

# Matched case-sensitively, with word boundaries and an optional plural "s".
ACRONYMS = [
    "AI",
    "GenAI",
    "AIoT",
    "XAI",
    "ANN",
    "CNN",
    "DNN",
    "RNN",
    "GNN",
    "LSTM",
    "GRU",
    "SNN",
    "NPU",
    "LLM",
    "NLP",
    "BERT",
    "ViT",
    "YOLO",
    "kNN",
]

# Close to AI hardware or AI-for-manufacturing, but common outside AI. Excluded by default.
AMBIGUOUS = [
    # compute-in-memory and MAC units often serve neural networks, but the terms do not name AI
    "compute-in-memory",
    "computing-in-memory",
    "computation-in-memory",
    "processing-in-memory",
    "in-memory computing",
    "in-memory computation",
    "in-memory processing",
    "multiply-accumulate",
    "multiply-and-accumulate",
    "multiplication-accumulation",
    "near-memory computing",
    "systolic array",
    "crossbar array",
    "cross-bar array",
    "memristor",
    "memristive",
    "vector-matrix multiplication",
    "matrix-vector multiplication",
    "dot product engine",
    "convolution accelerator",
    "convolution engine",
    "hardware accelerator",
    "ising machine",
    "virtual metrology",
    "predictive maintenance",
    "anomaly detection",
    "digital twin",
    "machine vision",
    "image recognition",
    "face recognition",
    "facial recognition",
    "face detection",
    "gesture recognition",
    # in descriptions mostly device boilerplate: microphone "voice recognition mode", input-device lists,
    # Sony/Canon image-sensor examples ("may perform object detection processing")
    "voice recognition",
    "object detection",
    "object recognition",
    "data mining",
    "fuzzy logic",
    "bayesian optimization",
    "automatic defect classification",
    "weight value",
    "weight data",
    "matrix multiplication",
    "analog computing",
]

# Contexts where an acronym does NOT mean AI. Matches of these patterns (case-sensitive) are blanked
# out before ACRONYMS are matched; each list is only run on texts that contain its acronym.
ACRONYM_FALSE_CONTEXTS = {
    # "AI" is often a typo for aluminium "Al", a label in chemical formulas or a variable name
    "AI": [
        r"\(AI\)",                                     # aluminum (AI), Formula (AI); "artificial intelligence (AI)" is caught anyway
        r"\(AI(?=[,;])",                                # cathode (AI, 2000 A)
        r"(?<=[/:])AI\b",                              # Ti/AI/TiN, Au:AI
        r"\bAI(?=[/:(])",                              # AI/ITO, AI:Ge, *-AI(R1)
        r"\bAI(?=\s*\d|\s+[xyz]\d*\b|-[\dIVX])",       # AI 2 O 3, AI x1 Ga 1-x1 N, ligand index AI-1-1
        r"(?<=\b[A-Z] )AI\b",                          # ligand / substituent labels: L AI, R AI
        r"(?<=\b[A-Z], )AI\b",                         # element lists: B, AI
        r"(?<=\b[A-Z][a-z], )AI\b",                    # element lists: Au, AI
        r"(?<=\b[A-Z][a-z] or )AI\b",                  # Ag or AI
        r"\bAI(?=, [A-Z][a-z]?\b)",                    # element lists: AI, Si, Ga
        r"\bAI(?=[-\u2013\u2014][A-Z][a-z]?\b)",          # alloys: AI-Li, AI-Si
        r"(?<=\b[A-Z][-\u2013\u2014])AI\b",               # N-AI
        r"(?<=\b[A-Z][a-z][-\u2013\u2014])AI\b",          # Ti-AI-Ti
        r"(?<=[\u00d7*=+\u00b7])AI\b|\bAI(?=\s*[\u00d7*=+\u00b7])",  # formula variables: V×AI×t
        r"(?<=[\u201c\"'])AI(?=[\u201d\"'])",                # quoted labels: items “AI”
        r"\bAI(?=[\s-]+(?i:alloy|bonding|wire|wiring|foil|film|electrode|pad|paste|powder|cathode|anode|complex|"
        r"layer|reflector|target|doped)s?\b)",           # AI wiring, AI BONDING WIRE, AI cathode, AI complex, AI-doped
    ],
    # Intel's XPU boilerplate: "Network Processing Units (NPUs)"
    "NPU": [
        r"[Nn]etwork[\s-]+[Pp]rocessing[\s-]+[Uu]nits?\s*\(NPUs?\)",
        r"\bNPUs?\s*\([Nn]etwork[\s-]+[Pp]rocessing[\s-]+[Uu]nits?\)",
    ],
}
