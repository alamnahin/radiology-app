import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import os
import sys
import pickle
import nltk
from types import ModuleType

# --- 1. PATH SETUP ---
# Points to the inner 'radmultibench' package
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(REPO_ROOT)

# --- 2. MOCKING THE MISSING MODULE (CRITICAL FIX) ---
# The pickle file expects 'radmultibench.data.Vocab', but importing that file 
# triggers heavy dependencies we don't have. We create a fake class to handle it.
class MockVocab:
    def __init__(self, freq): 
        self.freq = freq
        self.word2idx = {}
        self.idx2word = {}
        
    def __len__(self):
        return len(self.word2idx)

# Inject the mock module into Python's memory
if "radmultibench.data" not in sys.modules:
    dummy_data = ModuleType("radmultibench.data")
    dummy_data.Vocab = MockVocab
    sys.modules["radmultibench.data"] = dummy_data

# --- 3. IMPORTS ---
try:
    # Import only what we need. 
    from radmultibench.models.resnet_lstm import ResNetLSTMGenerationModel
    from radmultibench.config import get_cfg_defaults
except ImportError as e:
    st.error(f"❌ Import Error: {e}")
    st.info("Ensure your folder structure matches the deployment guide.")
    st.stop()

# --- 4. CONFIGURATION ---
st.set_page_config(page_title="RadMultiBench AI", page_icon="🩻", layout="wide")
DEVICE = torch.device("cpu")

MODEL_PATH = "best_model.pth"
VOCAB_PATH = "vocab.pkl"

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# --- 5. HELPERS ---

def get_resnet_transforms_inference():
    """Local transform definition to avoid importing complex data.py"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

@st.cache_resource
def load_resources():
    if not os.path.exists(VOCAB_PATH):
        st.error(f"❌ Missing {VOCAB_PATH}")
        st.stop()
    
    # Load vocab using the mock module we set up above
    with open(VOCAB_PATH, "rb") as f:
        vocab = pickle.load(f)
        
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Missing {MODEL_PATH}")
        st.stop()

    try:
        cfg = get_cfg_defaults()
        
        model = ResNetLSTMGenerationModel(
            vocab_size=len(vocab),
            embed_dim=cfg.MODEL.EMBED_DIM,
            lstm_hidden=cfg.MODEL.LSTM_HIDDEN_DIM,
            encoder_dim=cfg.MODEL.ENCODER_DIM,
            dropout=cfg.MODEL.DROPOUT,
            pad_idx=cfg.DATA.PAD_IDX,
            sos_idx=cfg.DATA.SOS_IDX,
            eos_idx=cfg.DATA.EOS_IDX
        )
        
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        # Clean module prefix if present
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        model.load_state_dict(new_state_dict)
        model.to(DEVICE)
        model.eval()
        
    except Exception as e:
        st.error(f"❌ Model Init Failed: {e}")
        st.stop()
    
    return model, vocab

def process_image(image_file):
    try:
        transform = get_resnet_transforms_inference()
        image = Image.open(image_file).convert("RGB")
        return transform(image).unsqueeze(0).to(DEVICE)
    except Exception as e:
        st.error(f"Processing Error: {e}")
        return None

def decode_caption(model, img_tensor, vocab, max_len=60):
    model.eval()
    with torch.no_grad():
        features, pooled = model.encoder(img_tensor)
        h, c = model.decoder.init_hidden_state(pooled)
        
        sos_idx = getattr(model, 'sos_idx', 2)
        eos_idx = getattr(model, 'eos_idx', 3)
        
        word = torch.tensor([sos_idx]).to(DEVICE)
        generated_tokens = []
        prev_word = ""
        
        for _ in range(max_len):
            embeddings = model.decoder.embed(word)
            h, c = model.decoder.lstm_cell(embeddings, (h, c))
            context, _ = model.decoder.attention(features, h)
            output = model.decoder.fc_out(torch.cat([h, context], dim=1))
            predicted_idx = output.argmax(dim=1).item()
            
            if predicted_idx == eos_idx:
                break
                
            # Decode Word
            word_str = "<unk>"
            if hasattr(vocab, 'idx2word'):
                # Normal access if vocab is standard object
                word_str = vocab.idx2word.get(predicted_idx, '<unk>')
            elif isinstance(vocab, dict):
                word_str = vocab.get(predicted_idx, '<unk>')
            
            # Repetition filtering
            if word_str == prev_word and word_str == '<unk>':
                pass
            elif word_str not in ['<sos>', '<pad>', '<eos>', '<unk>']:
                generated_tokens.append(word_str)
                prev_word = word_str
                
            word = torch.tensor([predicted_idx]).to(DEVICE)
            
        return " ".join(generated_tokens)

# --- 6. UI ---
st.title("🩻 RadMultiBench AI")
st.markdown("### Automated Radiology Report Generation")

with st.spinner("Loading Resources..."):
    model, vocab = load_resources()

col_upload, col_display = st.columns([1, 2])

with col_upload:
    st.subheader("1. Upload Scan")
    uploaded_file = st.file_uploader("Choose Chest X-Ray", type=["jpg", "png", "jpeg"])

with col_display:
    st.subheader("2. Analysis")
    sub_col1, sub_col2 = st.columns(2)
    
    with sub_col1:
        st.markdown("**Input Image**")
        if uploaded_file:
            # FIX: Changed use_column_width to use_container_width
            st.image(uploaded_file, use_container_width=True, caption="Scan")
        else:
            st.info("Waiting for upload...")

    with sub_col2:
        st.markdown("**Findings**")
        if uploaded_file:
            if st.button("Generate Report", type="primary", use_container_width=True):
                with st.spinner("Generating..."):
                    img = process_image(uploaded_file)
                    if img is not None:
                        try:
                            report = decode_caption(model, img, vocab)
                            st.success("Done")
                            st.text_area("Impression:", value=report, height=150)
                        except Exception as e:
                            st.error(f"Error: {e}")
        else:
            st.info("Upload image first.")

st.divider()
st.caption("RadMultiBench Research Demo")