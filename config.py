"""All paths, class definitions and hyper-parameters in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
MANIFEST = DATA_DIR / "manifest.csv"
MODEL_DIR = ROOT / "models"
CHECKPOINT_DIR = ROOT / "checkpoints"
REPORT_DIR = ROOT / "reports"
BEST_MODEL = CHECKPOINT_DIR / "best_model.pt"

SEED = 42
ARCH = "efficientnet_b0"          # mobilenet_v3_large | efficientnet_b0 | resnet50 | convnext_tiny
IMAGE_SIZE = 224
STORE_SHORT_SIDE = 256            # images are stored at this size to save disk and decode time
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMAGES_PER_CLASS = 220
MIN_IMAGES_PER_CLASS = 120        # a class with fewer usable photos is dropped, never padded
MAX_PER_OBSERVER = 5              # per class, so one photographer cannot dominate
LICENSES = "cc0,cc-by"            # both allow commercial reuse (CC-BY needs attribution)

BATCH_SIZE = 32
NUM_WORKERS = 2
DROPOUT = 0.3
HEAD_EPOCHS = 30
HEAD_LR = 1e-3
FINETUNE_EPOCHS = 8
FINETUNE_LR = 1e-4                # backbone layers
FINETUNE_HEAD_LR = 3e-4
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.1
UNFREEZE_BLOCKS = 3               # number of final feature blocks to fine-tune
PATIENCE = 3

MIN_UPLOAD_SIDE = 64
MAX_UPLOAD_MB = 20

# (display name, iNaturalist scientific name, flags)
# flags: "d" = domestic/zoo animal, so also accept non-"research grade" observations
#        "a" = adults only (insects: avoids eggs and caterpillars)
CLASSES = [
    ("Dog", "Canis familiaris", "d"), ("Cat", "Felis catus", "d"),
    ("Horse", "Equus caballus", "d"), ("Donkey", "Equus asinus", "d"),
    ("Cow", "Bos taurus", "d"), ("Sheep", "Ovis aries", "d"),
    ("Goat", "Capra hircus", "d"), ("Pig or Wild Boar", "Sus scrofa", "d"),
    ("Chicken", "Gallus gallus", "d"), ("Lion", "Panthera leo", ""),
    ("Tiger", "Panthera tigris", "d"), ("Leopard", "Panthera pardus", ""),
    ("Cheetah", "Acinonyx jubatus", ""), ("Jaguar", "Panthera onca", "d"),
    ("Gray Wolf", "Canis lupus", "d"), ("Red Fox", "Vulpes vulpes", ""),
    ("Coyote", "Canis latrans", ""), ("Brown Bear", "Ursus arctos", ""),
    ("American Black Bear", "Ursus americanus", ""), ("Polar Bear", "Ursus maritimus", "d"),
    ("Giant Panda", "Ailuropoda melanoleuca", "d"), ("Red Panda", "Ailurus fulgens", "d"),
    ("Elephant", "Loxodonta", ""), ("Giraffe", "Giraffa", ""),
    ("Zebra", "Equus quagga", ""), ("Hippopotamus", "Hippopotamus amphibius", ""),
    ("Rhinoceros", "Rhinocerotidae", ""), ("Bison", "Bison bison", ""),
    ("Moose", "Alces alces", ""), ("White-tailed Deer", "Odocoileus virginianus", ""),
    ("Camel", "Camelus", "d"), ("Kangaroo", "Macropus", ""),
    ("Koala", "Phascolarctos cinereus", ""), ("Raccoon", "Procyon lotor", ""),
    ("Skunk", "Mephitis mephitis", ""), ("Porcupine", "Erethizon dorsatum", ""),
    ("Hedgehog", "Erinaceus europaeus", ""), ("Squirrel", "Sciurus carolinensis", ""),
    ("Chipmunk", "Tamias striatus", ""), ("Rabbit", "Oryctolagus cuniculus", "d"),
    ("Capybara", "Hydrochoerus hydrochaeris", ""), ("Beaver", "Castor canadensis", ""),
    ("River Otter", "Lontra canadensis", ""), ("Meerkat", "Suricata suricatta", ""),
    ("Sloth", "Bradypus", ""), ("Chimpanzee", "Pan troglodytes", "d"),
    ("Gorilla", "Gorilla", "d"), ("Orangutan", "Pongo", "d"),
    ("Baboon", "Papio", ""), ("Ring-tailed Lemur", "Lemur catta", "d"),
    ("Bat", "Chiroptera", ""), ("Armadillo", "Dasypus novemcinctus", ""),
    ("Warthog", "Phacochoerus africanus", ""), ("Spotted Hyena", "Crocuta crocuta", ""),
    ("Dolphin", "Tursiops", ""), ("Humpback Whale", "Megaptera novaeangliae", ""),
    ("Orca", "Orcinus orca", ""), ("Seal", "Phoca vitulina", ""),
    ("Sea Lion", "Zalophus californianus", ""), ("Walrus", "Odobenus rosmarus", ""),
    ("Bald Eagle", "Haliaeetus leucocephalus", ""), ("Barn Owl", "Tyto alba", ""),
    ("Great Horned Owl", "Bubo virginianus", ""), ("Peacock", "Pavo cristatus", "d"),
    ("Flamingo", "Phoenicopterus", ""), ("Penguin", "Spheniscidae", ""),
    ("Ostrich", "Struthio camelus", ""), ("Swan", "Cygnus olor", ""),
    ("Mallard Duck", "Anas platyrhynchos", ""), ("Canada Goose", "Branta canadensis", ""),
    ("Pelican", "Pelecanus", ""), ("Toucan", "Ramphastos", ""),
    ("Macaw", "Ara", ""), ("Hummingbird", "Trochilidae", ""),
    ("Woodpecker", "Picidae", ""), ("Pigeon", "Columba livia", ""),
    ("Great Blue Heron", "Ardea herodias", ""), ("Puffin", "Fratercula arctica", ""),
    ("Wild Turkey", "Meleagris gallopavo", ""), ("Alligator", "Alligator mississippiensis", ""),
    ("Crocodile", "Crocodylus", ""), ("Sea Turtle", "Chelonia mydas", ""),
    ("Tortoise", "Testudinidae", ""), ("Iguana", "Iguana iguana", ""),
    ("Chameleon", "Chamaeleonidae", ""), ("Cobra", "Naja", ""),
    ("Rattlesnake", "Crotalus", ""), ("Frog or Toad", "Anura", ""),
    ("Salamander", "Caudata", ""), ("Shark", "Selachimorpha", ""),
    ("Clownfish", "Amphiprion", ""), ("Seahorse", "Hippocampus", ""),
    ("Stingray", "Myliobatiformes", ""), ("Octopus", "Octopoda", ""),
    ("Jellyfish", "Scyphozoa", ""), ("Starfish", "Asteroidea", ""),
    ("Crab", "Brachyura", ""), ("Lobster", "Homarus", ""),
    ("Snail", "Helicidae", ""), ("Honey Bee", "Apis mellifera", "a"),
    ("Ladybug", "Coccinellidae", "a"), ("Monarch Butterfly", "Danaus plexippus", "a"),
    ("Dragonfly", "Anisoptera", "a"), ("Spider", "Araneae", ""),
    ("Scorpion", "Scorpiones", ""), ("Praying Mantis", "Mantodea", ""),
]
