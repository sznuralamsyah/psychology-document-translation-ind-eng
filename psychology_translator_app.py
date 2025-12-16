# psychology_translator_app.py
import streamlit as st
import torch
from transformers import MarianMTModel, MarianTokenizer
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq
from datasets import load_dataset
import re
import time
import os

# =========== SETUP PAGE ===========
st.set_page_config(
    page_title="Psychology Document Translator",
    page_icon="🧠",
    layout="wide"
)

# =========== CUSTOM CSS ===========
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        color: #2D3748;
        text-align: center;
        margin-bottom: 1rem;
        background: linear-gradient(90deg, #4299E1, #667EEA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #4A5568;
        text-align: center;
        margin-bottom: 2rem;
    }
    .translate-btn {
        background: linear-gradient(90deg, #4299E1, #667EEA);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.1rem;
        cursor: pointer;
        transition: transform 0.2s;
        width: 100%;
        margin-top: 1rem;
    }
    .translate-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(66, 153, 225, 0.3);
    }
    .input-box, .output-box {
        background-color: #2D3748;  /* Abu-abu tua */
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid #4A5568;  /* Border abu-abu sedang */
        min-height: 300px;
        font-size: 1rem;
        line-height: 1.6;
        color: #FFFFFF;  /* Teks putih */
    }
    
    /* Efek khusus untuk output box */
    .output-box {
        border-color: #63B3ED;  /* Border biru muda */
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    
    /* Input textarea styling */
    .stTextArea textarea {
        background-color: #2D3748 !important;
        color: #FFFFFF !important;
        border: 2px solid #4A5568 !important;
    }
    
    /* Placeholder text */
    .stTextArea textarea::placeholder {
        color: #A0AEC0 !important;
    }
    .stat-card {
        background: #2D3748;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .model-info {
        background: linear-gradient(135deg, #EBF8FF, #BEE3F8);
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .loading-spinner {
        text-align: center;
        padding: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# =========== SIDEBAR ===========
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/psychology.png", width=80)
    st.title("🧠 Psychology Translator")
    st.markdown("---")
    
    st.subheader("📊 Model Status")
    
    # Check if model exists
    model_exists = os.path.exists("./marianmt_psychology_final")
    
    if model_exists:
        st.success("✅ Model trained and ready!")
        status_text = "Trained Model"
        status_color = "green"
    else:
        st.warning("⚠️ Model not trained yet")
        status_text = "Pretrained Model"
        status_color = "orange"
    
    # Model info
    st.markdown(f"""
    <div style='background-color:#{status_color}15; padding:1rem; border-radius:8px; border-left:4px solid #{status_color};'>
        <strong>Status:</strong> {status_text}<br>
        <strong>Type:</strong> MarianMT ID-EN<br>
        <strong>Fine-tuned:</strong> {"Yes" if model_exists else "No"}
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.subheader("⚙️ Translation Settings")
    
    # Max length slider
    max_length = st.slider(
        "Max Translation Length",
        min_value=64,
        max_value=512,
        value=256,
        step=32,
        help="Maximum tokens for translation output"
    )
    
    # Beam search width
    num_beams = st.slider(
        "Beam Search Width",
        min_value=1,
        max_value=8,
        value=4,
        help="Higher values = better quality but slower"
    )
    
    st.markdown("---")
    
    # Training section (collapsible)
    with st.expander("🔄 Train New Model", expanded=False):
        st.info("This will fine-tune the model on your psychology dataset")
        
        if st.button("🚀 Start Training", key="train_button"):
            st.session_state.train_model = True
            st.rerun()
        
        if st.button("📥 Load Pretrained Only", key="load_button"):
            st.session_state.train_model = False
            st.rerun()

# =========== MODEL FUNCTIONS ===========
@st.cache_resource
def load_translation_model():
    """Load the translation model"""
    try:
        if os.path.exists("./marianmt_psychology_final"):
            model_path = "./marianmt_psychology_final"
            model_type = "Fine-tuned Psychology"
        else:
            model_path = "Helsinki-NLP/opus-mt-id-en"
            model_type = "Pretrained General"
        
        tokenizer = MarianTokenizer.from_pretrained(model_path)
        model = MarianMTModel.from_pretrained(model_path)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        return model, tokenizer, device, model_type
        
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None

def translate_text(model, tokenizer, device, text, max_length=256, num_beams=4):
    """Translate Indonesian text to English"""
    try:
        # Split long text into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        if len(sentences) > 1:
            # Translate sentence by sentence for better quality
            translations = []
            for sentence in sentences:
                if len(sentence.strip()) > 3:  # Only translate meaningful sentences
                    translated = translate_single(model, tokenizer, device, sentence.strip(), max_length, num_beams)
                    translations.append(translated)
                else:
                    translations.append(sentence)
            return " ".join(translations)
        else:
            # Single sentence
            return translate_single(model, tokenizer, device, text, max_length, num_beams)
            
    except Exception as e:
        st.error(f"Translation error: {e}")
        return ""

def translate_single(model, tokenizer, device, text, max_length, num_beams):
    """Translate a single sentence"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
            no_repeat_ngram_size=2
        )
    
    translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return translation

# =========== TRAINING FUNCTION ===========
def train_model():
    """Function to train the model (called from sidebar)"""
    with st.spinner("🚀 Training model on psychology data..."):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Update progress
            status_text.text("Loading dataset...")
            progress_bar.progress(10)
            
            # Load dataset
            dataset = load_dataset(
                "json",
                data_files={
                    "train": "data_train.jsonl",
                    "test": "data_test.jsonl"
                }
            )
            
            status_text.text(f"Dataset loaded: {len(dataset['train'])} samples")
            progress_bar.progress(30)
            
            # Load base model
            model_name = "Helsinki-NLP/opus-mt-id-en"
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name)
            
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            
            status_text.text("Preprocessing data...")
            progress_bar.progress(50)
            
            # Preprocessing function
            def preprocess_batch(batch):
                inputs = batch["source"]
                targets = batch["target"]
                
                model_inputs = tokenizer(
                    inputs,
                    max_length=128,
                    truncation=True,
                    padding="max_length"
                )
                
                with tokenizer.as_target_tokenizer():
                    labels = tokenizer(
                        targets,
                        max_length=128,
                        truncation=True,
                        padding="max_length"
                    )
                
                labels_input_ids = labels["input_ids"]
                for i in range(len(labels_input_ids)):
                    labels_input_ids[i] = [
                        token if token != tokenizer.pad_token_id else -100 
                        for token in labels_input_ids[i]
                    ]
                
                model_inputs["labels"] = labels_input_ids
                return model_inputs
            
            # Tokenize dataset
            tokenized_dataset = dataset.map(
                preprocess_batch,
                batched=True,
                remove_columns=dataset["train"].column_names
            )
            
            status_text.text("Setting up training...")
            progress_bar.progress(70)
            
            # Training arguments
            training_args = Seq2SeqTrainingArguments(
                output_dir="./marianmt_psychology",
                eval_strategy="epoch",
                learning_rate=5e-5,
                per_device_train_batch_size=4,
                per_device_eval_batch_size=4,
                num_train_epochs=3,  # Reduced for demo
                weight_decay=0.01,
                save_total_limit=1,
                predict_with_generate=True,
                logging_steps=10,
                save_strategy="epoch",
                fp16=False,
                report_to="none"
            )
            
            # Trainer
            trainer = Seq2SeqTrainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_dataset["train"],
                eval_dataset=tokenized_dataset["test"],
                tokenizer=tokenizer,
                data_collator=DataCollatorForSeq2Seq(
                    tokenizer=tokenizer,
                    model=model,
                    padding=True
                )
            )
            
            status_text.text("Training in progress...")
            progress_bar.progress(85)
            
            # Train
            trainer.train()
            
            status_text.text("Saving model...")
            progress_bar.progress(95)
            
            # Save model
            trainer.save_model("./marianmt_psychology_final")
            tokenizer.save_pretrained("./marianmt_psychology_final")
            
            progress_bar.progress(100)
            status_text.text("✅ Training completed!")
            
            st.success("Model trained and saved successfully!")
            
            # Clear cache to reload model
            st.cache_resource.clear()
            
        except Exception as e:
            st.error(f"Training failed: {e}")

# =========== MAIN APP ===========
def main():
    # Header
    st.markdown('<h1 class="main-header">🧠 Psychology Document Translator</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Translate Indonesian Psychology Texts to English with AI</p>', unsafe_allow_html=True)
    
    # Handle training request
    if 'train_model' in st.session_state and st.session_state.train_model:
        train_model()
        del st.session_state.train_model
    
    # Load model
    with st.spinner("Loading translation model..."):
        model, tokenizer, device, model_type = load_translation_model()
    
    if model is None:
        st.error("Failed to load translation model. Please check the model files.")
        return
    
    # Model info display
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <h3>📊 Model Type</h3>
            <p style="font-size: 1.2rem; font-weight: bold; color: #4299E1;">{model_type}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        device_name = "GPU 🚀" if device.type == "cuda" else "CPU ⚡"
        st.markdown(f"""
        <div class="stat-card">
            <h3>💻 Device</h3>
            <p style="font-size: 1.2rem; font-weight: bold; color: #48BB78;">{device_name}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <h3>📈 Max Length</h3>
            <p style="font-size: 1.2rem; font-weight: bold; color: #ED8936;">{max_length} tokens</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Main translation area
    st.markdown("---")
    st.subheader("📝 Translation Interface")
    
    col_input, col_output = st.columns(2)
    
    with col_input:
        st.markdown("### 🇮🇩 Indonesian Input")
        
        # Example selector
        example = st.selectbox(
            "Try an example:",
            ["Select example...", 
             "Psychology Therapy Note",
             "Research Abstract", 
             "Self-Help Text",
             "Clinical Assessment"]
        )
        
        # Example texts
        examples = {
            "Psychology Therapy Note": """Pasien melaporkan peningkatan dalam mengelola gejala kecemasan setelah 8 sesi terapi kognitif-perilaku. Frekuensi serangan panik berkurang dari 3-4 kali per minggu menjadi 1 kali dalam dua minggu terakhir. Pasien konsisten mempraktikkan teknik pernapasan dalam dan menunjukkan pemahaman yang lebih baik tentang pola pikir negatif otomatis. Target selanjutnya adalah meningkatkan keterampilan sosial dalam situasi kelompok.""",
            
            "Research Abstract": """Studi ini mengevaluasi efektivitas intervensi mindfulness berbasis aplikasi untuk mengurangi gejala depresi pada populasi dewasa muda. Partisipan (N=200) secara acak ditugaskan ke kelompok intervensi atau kontrol. Hasil menunjukkan penurunan signifikan dalam skor PHQ-9 pada kelompok intervensi setelah 6 minggu. Temuan ini mendukung penggunaan teknologi digital dalam intervensi kesehatan mental.""",
            
            "Self-Help Text": """Ketika menghadapi pikiran negatif, cobalah teknik "thought stopping". Katakan "stop" pada diri sendiri, lalu gantikan dengan pemikiran yang lebih realistis. Ingat bahwa perasaan bukanlah fakta. Praktekkan self-compassion dengan memperlakukan diri sendiri seperti Anda memperlakukan teman baik.""",
            
            "Clinical Assessment": """Assessment psikologis mengungkapkan gejala depresi ringan hingga sedang dengan skor BDI 18. Pasien melaporkan kesulitan tidur, kehilangan minat pada aktivitas yang sebelumnya dinikmati, dan kesulitan berkonsentrasi. Tidak ada indikasi pikiran bunuh diri. Rekomendasi: Terapi kognitif-perilaku mingguan dan monitoring gejala."""
        }
        
        # Text input area
        default_text = examples.get(example, "")
        input_text = st.text_area(
            "Enter psychology text in Indonesian:",
            value=default_text,
            height=250,
            placeholder="Masukkan teks psikologi dalam Bahasa Indonesia di sini...\n\nContoh: 'Pasien menunjukkan peningkatan dalam regulasi emosi setelah intervensi mindfulness.'",
            key="input_text"
        )
        
        # Text statistics
        if input_text:
            words = len(input_text.split())
            chars = len(input_text)
            sentences = len(re.split(r'(?<=[.!?])\s+', input_text))
            
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            with col_stat1:
                st.metric("Words", words)
            with col_stat2:
                st.metric("Characters", chars)
            with col_stat3:
                st.metric("Sentences", sentences)
    
    with col_output:
        st.markdown("### 🇬🇧 English Translation")
        
        # Translate button
        if st.button("🚀 Translate Now", key="translate_btn"):
            if input_text.strip():
                with st.spinner("Translating..."):
                    start_time = time.time()
                    
                    # Perform translation
                    translation = translate_text(
                        model, tokenizer, device, 
                        input_text, max_length, num_beams
                    )
                    
                    end_time = time.time()
                    translation_time = end_time - start_time
                    
                    # Display translation
                    st.markdown(f'<div class="output-box">{translation}</div>', unsafe_allow_html=True)
                    
                    # Translation stats
                    st.markdown(f"**Translation time:** {translation_time:.2f} seconds")
                    
                    # Show comparison for short texts
                    if len(input_text.split()) < 30:
                        st.markdown("---")
                        st.markdown("**Comparison:**")
                        st.markdown(f"**ID:** {input_text}")
                        st.markdown(f"**EN:** {translation}")
            else:
                st.warning("Please enter some text to translate!")
        
        # Placeholder when no translation
        else:
            st.markdown("""
            <div class="output-box" style="color: #718096; font-style: italic; display: flex; align-items: center; justify-content: center; text-align: center;">
                <div>
                    <p style="font-size: 1.2rem;">Translation will appear here</p>
                    <p style="font-size: 0.9rem;">Click the "Translate Now" button to start</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # Additional features
    st.markdown("---")
    
    with st.expander("📚 About This Model", expanded=False):
        st.markdown("""
        ### Psychology Document Translation Model
        
        **Purpose:**
        - Translate Indonesian psychology texts to English
        - Preserve specialized psychology terminology
        - Handle clinical notes, research papers, and self-help materials
        
        **Technical Details:**
        - Base Model: MarianMT (Helsinki-NLP/opus-mt-id-en)
        - Fine-tuned on: Psychology parallel corpus (300+ sentence pairs)
        - Max Sequence Length: 512 tokens
        - Architecture: Transformer-based encoder-decoder
        
        **Supported Content:**
        - Therapy session notes
        - Psychological assessments
        - Research abstracts
        - Self-help and psychoeducation materials
        - Clinical documentation
        
        **Limitations:**
        - May struggle with very technical medical terminology
        - Context beyond sentence level may be limited
        - Cultural nuances may require manual review
        """)
    
    with st.expander("💡 Tips for Better Translations", expanded=False):
        st.markdown("""
        ### How to Get the Best Results:
        
        1. **Use Complete Sentences:** Write in full sentences rather than fragments
        2. **Be Specific with Terms:** Use standard psychology terminology
        3. **Check Context:** Ensure the context is clear within each sentence
        4. **Review Output:** Always review translations for critical documents
        5. **Break Long Texts:** For very long documents, translate in sections
        
        ### Common Psychology Terms:
        - **Terapi perilaku kognitif** → Cognitive behavioral therapy
        - **Regulasi emosi** → Emotion regulation
        - **Kesadaran diri** → Self-awareness
        - **Resiliensi** → Resilience
        - **Mindfulness** → Mindfulness (often kept as is)
        
        ### Example Workflow:
        1. Enter Indonesian psychology text
        2. Click "Translate Now"
        3. Review English output
        4. Make minor adjustments if needed
        5. Use for your intended purpose
        """)
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #718096; padding: 1rem;">
            <p>Psychology Document Translation System | 
            <a href="https://huggingface.co/Helsinki-NLP/opus-mt-id-en" target="_blank">MarianMT Model</a> | 
            Fine-tuned for Psychology | 
            NLP Project 2024</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# =========== RUN APP ===========
if __name__ == "__main__":
    main()