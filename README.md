# =============================================================================
# TUGAS BESAR KECERDASAN BUATAN - KASUS 7: ANALISIS SENTIMEN HOTEL
# Materi: NLP, Text Mining, Probabilitas & Klasifikasi
# Teknik: Bag-of-Words & Naive Bayes Classifier (Manual Implementation)
# =============================================================================

import numpy as np

# =============================================================================
# 1. DATASET (MANUAL)
# =============================================================================
# Karena tidak boleh pakai Pandas/Load CSV eksternal, kita buat dataset dummy
# Representasi Label: 0 = Negatif, 1 = Netral, 2 = Positif
# =============================================================================

raw_data = [
    # Ulasan Positif (Label 2)
    ("Kamar sangat bersih dan nyaman sekali", 2),
    ("Pelayanan ramah makanan enak", 2),
    ("Lokasi strategis dekat pusat kota", 2),
    ("Suka sekali dengan kolam renang yang luas", 2),
    ("Pengalaman menginap yang luar biasa bagus", 2),
    
    # Ulasan Netral (Label 1)
    ("Kamar standar saja sesuai harga", 1),
    ("Lokasi oke tapi parkiran agak sempit", 1),
    ("Menu sarapan biasa saja tidak istimewa", 1),
    ("Cukup untuk tidur semalam", 1),
    
    # Ulasan Negatif (Label 0)
    ("Pelayanan sangat lambat dan kasar", 0),
    ("Kamar mandi kotor dan bau tidak enak", 0),
    ("Sangat kecewa dengan kebersihan kamar", 0),
    ("AC rusak dan air panas tidak jalan", 0),
    ("Tidak akan kembali lagi kesini buruk", 0)
]

# Pisahkan teks dan label
X_raw = [item[0] for item in raw_data]
y_raw = np.array([item[1] for item in raw_data])

print(f"Jumlah Data Total: {len(X_raw)}")
print("-" * 50)

# =============================================================================
# 2. TEXT MINING & NLP (PREPROCESSING)
# =============================================================================

def simple_preprocess(text):
    """
    Membersihkan teks: lowercase, hapus tanda baca sederhana, tokenisasi.
    """
    # 1. Case folding (Lowercase)
    text = text.lower()
    
    # 2. Menghapus tanda baca manual (tanpa library regex)
    punctuations = '''!()-[]{};:'"\,<>./?@#$%^&*_~'''
    no_punct = ""
    for char in text:
        if char not in punctuations:
            no_punct = no_punct + char
    
    # 3. Tokenization (Split by spasi)
    tokens = no_punct.split()
    return tokens

# Buat Vocabulary (Kamus Kata Unik)
vocab = set()
processed_docs = []

for doc in X_raw:
    tokens = simple_preprocess(doc)
    processed_docs.append(tokens)
    for token in tokens:
        vocab.add(token)

# Ubah set ke list agar punya urutan index yang tetap
vocab_list = sorted(list(vocab))
vocab_index = {word: i for i, word in enumerate(vocab_list)}

print(f"Ukuran Vocabulary: {len(vocab_list)} kata unik")
print(f"Contoh Vocabulary: {vocab_list[:10]}")

# =============================================================================
# 3. FEATURE EXTRACTION (BAG OF WORDS)
# =============================================================================

def text_to_vector(tokens, vocab_index):
    """Mengubah list kata menjadi vektor angka (frekuensi)"""
    vector = np.zeros(len(vocab_index))
    for token in tokens:
        if token in vocab_index:
            index = vocab_index[token]
            vector[index] += 1
    return vector

# Buat Matrix X (Fitur)
X_matrix = np.zeros((len(processed_docs), len(vocab_list)))

for i, tokens in enumerate(processed_docs):
    X_matrix[i] = text_to_vector(tokens, vocab_index)

print(f"Shape Matrix Fitur: {X_matrix.shape}")
print("-" * 50)

# =============================================================================
# 4. TRAINING: NAIVE BAYES CLASSIFIER (FROM SCRATCH)
# =============================================================================
# Kita hitung Probabilitas (Likelihood) setiap kata terhadap setiap kelas.
# Rumus P(Word|Class) = (Count(Word in Class) + 1) / (Total Words in Class + Vocab Size)
# (+1 adalah Laplace Smoothing agar tidak ada probabilitas 0)

classes = np.unique(y_raw)
n_classes = len(classes)
n_vocab = len(vocab_list)

# Dictionary untuk menyimpan parameter model
model = {
    'class_priors': {}, # P(Class)
    'word_probs': {}    # P(Word|Class)
}

print("Memulai Training Manual...")

for c in classes:
    # Ambil semua dokumen yang labelnya c
    X_c = X_matrix[y_raw == c]
    
    # 1. Hitung Prior Probability P(Class)
    # Berapa persen data yang masuk kategori ini?
    model['class_priors'][c] = len(X_c) / len(X_raw)
    
    # 2. Hitung Jumlah Kata per Kelas
    # Jumlahkan semua vektor di kelas ini menjadi satu vektor total
    word_counts = np.sum(X_c, axis=0)
    total_words_in_class = np.sum(word_counts)
    
    # 3. Hitung Likelihood P(Word|Class) dengan Laplace Smoothing
    # Rumus: (freq_kata + 1) / (total_kata_di_kelas + jumlah_vocab)
    likelihoods = (word_counts + 1) / (total_words_in_class + n_vocab)
    model['word_probs'][c] = likelihoods

print("Training Selesai.")
print("-" * 50)

# =============================================================================
# 5. TESTING / PREDICTION FUNCTION
# =============================================================================

def predict(text, model, vocab_index):
    tokens = simple_preprocess(text)
    
    # Inisialisasi skor probabilitas (menggunakan Log agar tidak underflow)
    # Logika: log(A * B) = log(A) + log(B)
    class_scores = {}
    
    for c in model['class_priors']:
        # Mulai dengan log prior
        log_prob = np.log(model['class_priors'][c])
        
        # Tambahkan log likelihood untuk setiap kata yang ada di text
        for token in tokens:
            if token in vocab_index:
                idx = vocab_index[token]
                # Ambil probabilitas kata tersebut di kelas c
                word_prob = model['word_probs'][c][idx]
                log_prob += np.log(word_prob)
            # Jika kata tidak ada di vocab training, kita abaikan (atau bisa dianggap netral)
            
        class_scores[c] = log_prob
    
    # Cari skor tertinggi
    predicted_class = max(class_scores, key=class_scores.get)
    return predicted_class, class_scores

# =============================================================================
# 6. UJI COBA (DEMO) & ANALISIS HASIL
# =============================================================================

# Label Map untuk display
label_map = {0: "NEGATIF", 1: "NETRAL", 2: "POSITIF"}

test_sentences = [
    "Kamar mandi bau dan kotor sekali",         # Seharusnya Negatif
    "Pelayanan hotel ini luar biasa ramah",     # Seharusnya Positif
    "Parkiran sempit tapi lokasi lumayan",      # Seharusnya Netral/Campuran
    "Sangat kecewa tidur tidak nyenyak",        # Seharusnya Negatif
    "Makanannya enak",                          # Seharusnya Positif
]

print("\n=== HASIL PENGUJIAN DATA BARU ===")
for text in test_sentences:
    pred, scores = predict(text, model, vocab_index)
    print(f"\nUlasan: '{text}'")
    print(f"Prediksi Sistem: [{label_map[pred]}]")
    # Tampilkan skor log (semakin mendekati 0 atau makin besar angkanya, makin mungkin)
    print(f"Log-Scores: Neg={scores[0]:.2f}, Net={scores[1]:.2f}, Pos={scores[2]:.2f}")

# =============================================================================
# 7. ANALISIS KRITIS (UNTUK LAPORAN)
# =============================================================================
"""
Analisis Teknik (Lessons Learned):
1. Preprocessing Manual: Membersihkan teks tanpa library NLTK cukup menantang karena
   harus menangani tanda baca satu per satu.
2. Efek Data Terbatas: Karena dataset dummy kecil, kata yang tidak ada di vocabulary
   (Out of Vocabulary) tidak akan mempengaruhi skor, yang bisa mengurangi akurasi 
   pada kalimat yang kompleks.
3. Naive Bayes: Sangat cepat dan efisien menggunakan operasi matriks NumPy, 
   namun mengasumsikan setiap kata berdiri sendiri (independen), padahal dalam kalimat,
   urutan kata ("tidak" + "suka") sangat berpengaruh.
"""

