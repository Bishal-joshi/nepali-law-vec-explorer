import numpy as np
import json
from scipy.special import expit
from sklearn.metrics.pairwise import cosine_similarity


W_in = np.load("./LawVecModelEmbeddings/W_in.npy")
W_out = np.load("./LawVecModelEmbeddings/W_out.npy")

with open("./LawVecModelEmbeddings/idx2word.json", "r") as f:
    idx2word = json.load(f)

# Convert string keys to integers
idx2word = {int(k): v for k, v in idx2word.items()}

with open("./LawVecModelEmbeddings/word2idx.json", "r") as f:
    word2idx = json.load(f)


class LawVec:
    def __init__(self, vocab_size, emb_dim=50, lr=0.01, neg_samples=5):
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.lr = lr
        self.neg_samples = neg_samples
        # Small random init for both input and output embeddings
        self.W_in = np.random.uniform(-0.5/emb_dim,
                                      0.5/emb_dim, (vocab_size, emb_dim))
        self.W_out = np.random.uniform(-0.5/emb_dim,
                                       0.5/emb_dim, (vocab_size, emb_dim))

    def sigmoid(self, x):
        return expit(x)  # stable sigmoid

    def get_vector(self, word):
        return self.W_in[word2idx[word]]

    def most_similar(self, word, topn=5):
        """
        Returns a list of tuples: (similar_word, similarity_score)
        """
        vec = self.get_vector(word).reshape(1, -1)
        sims = cosine_similarity(vec, self.W_in)[0]
        best = np.argsort(-sims)[:topn+1]  # topn + self

        results = []
        for idx in best:
            similar_word = idx2word[idx]
            if similar_word != word:  # skip the word itself
                results.append((similar_word, float(sims[idx])))
        return results[:topn]

    def analogy(self, word_a, word_b, word_c, topn=5):
        """
        Returns a list of tuples: (predicted_word, similarity_score)
        """
        vec = self.get_vector(word_a) - \
            self.get_vector(word_b) + self.get_vector(word_c)
        sims = cosine_similarity(vec.reshape(1, -1), self.W_in)[0]
        # include some extra to skip input words
        best = np.argsort(-sims)[:topn+len([word_a, word_b, word_c])]
        results = []
        for idx in best:
            predicted_word = idx2word[idx]
            if predicted_word not in [word_a, word_b, word_c]:  # skip input words
                results.append((predicted_word, float(sims[idx])))
            if len(results) >= topn:  # stop when topn results are collected
                break

        return results


model = LawVec(vocab_size=len(word2idx), emb_dim=W_in.shape[1])
model.W_in = W_in
model.W_out = W_out
