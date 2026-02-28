import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Set device
# AI Generated
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class Embedding(nn.Module):

    '''
    Embedding

    Args:
    d_model: dimention of the embeddings
    num_embeddings: size of vocabulary
    '''
    def __init__(self, d_model, num_embeddings):
        super().__init__()

        # dimension of embeddings
        self.d_model = d_model

        # number of embeddings
        self.num_embeddings = num_embeddings

        # reference to embedding object
        self.input_embedding = nn.Embedding(self.num_embeddings, self.d_model)

    def forward(self, src):

        # returns embeddings of src scaled by sqrt(d_model)
        return self.input_embedding(src) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):

    '''
    Positional Encoding

    Args:
    d_model: dimention of the embeddings
    seq_len: size of vocabulary
    dropout: ratio of tokens to be zeroed out (regularization method)
    '''
    def __init__(self, d_model, seq_len, dropout: float):
        super().__init__()

        # dimension of embeddings
        self.d_model = d_model

        # number of embeddings
        self.seq_len = seq_len

        # reference to dropout object initialized with dropout arg
        self.dropout = nn.Dropout(dropout)

        # setting up positional encoding values
        pos_enc = torch.zeros(self.seq_len, self.d_model)

        # assigns positional encoding values to matrix
        positions = torch.arange(0, self.seq_len).float().unsqueeze(1) #unsqueeze to broadcast
        scaling = torch.exp(torch.arange(0, self.d_model, 2) * math.log(10000)/self.d_model)

        # rearranged expression for efficiency (low-level implementation often relies on this identity anyways)
        pos_enc[:, 0::2] = torch.sin(positions/scaling)
        pos_enc[:, 1::2] = torch.cos(positions/scaling)

        # matching 3D shape of embeddings input
        pos_enc = pos_enc.unsqueeze(0)

        # establishing positional encodings are not learnable parameters
        self.register_buffer("pos_enc", pos_enc)

    def forward(self, embeddings):

        assert embeddings.size(1) <= self.seq_len, f"The # of embeddings is greater than the allocated sequence length. # embdeddings: {embeddings.size(1)} seq_len: {self.seq_len}"

        # returns sum of embeddings and positional encoding values that fit 
        return self.dropout(embeddings + self.pos_enc[:, :embeddings.size(1)])
    
def scaled_dot_product_attention(queries, keys, values, dropout = None, mask = None):

    d_k = keys.size(-1)

    # applies matrix multiplication and scale operations on queries 
    # and keys to create weights on values
    weights = torch.matmul(queries, keys.mT)/math.sqrt(d_k)

    # applies optional mask
    if mask is not None:
        weights = torch.where(mask == False, -math.inf, weights)

    # applies softmax on weights to create prob. distributions of 
    # each token at each entry along last dimension corresponding to tokens
    softmaxed_weights = torch.softmax(weights, dim = -1)

    if dropout is not None:
        weights = dropout(weights)

    # matrix multiplication between weights and values
    output = torch.matmul(softmaxed_weights, values)

    return output, softmaxed_weights

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout: float):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        assert d_model % num_heads == 0 # d_model is divisible by the number of heads

        self.d_k = d_model // num_heads # dimensions per head

        # randomly initialize W^Q, W^K, W^V, and W^O
        self.W_q = nn.Linear(self.d_model, self.d_model)
        self.W_k = nn.Linear(self.d_model, self.d_model)
        self.W_v = nn.Linear(self.d_model, self.d_model)
        self.W_o = nn.Linear(self.d_model, self.d_model) # d_model = num_heads * self.d_k

        # initializes dropout value
        self.dropout = nn.Dropout(dropout)


    def forward(self, Q, K, V, mask = None):

        batch_size = Q.size(0) # number of token sequences
        seq_len = Q.size(1) # number of tokens in a sequence

        # matrix multiplication between Q, K, V and respective parameter matrices
        query = self.W_q(Q)
        key = self.W_k(K)
        value = self.W_v(V)

        # reshapes query, key, value matrices to shape (batch_size, num_heads, seq_len, d_k)
        query = query.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        key = key.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        value = value.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # runs scaled dot product attention on all inputs
        heads, _ = scaled_dot_product_attention(query, key, value, self.dropout, mask)

        # reshapes output so that it's of size (batch_size, seq_len, d_model)
        heads = heads.transpose(1, 2).contiguous()
        heads = heads.view(batch_size, heads.size(1), self.d_model)

        # multiplies by W^O
        output = self.W_o(heads)

        return output
    
class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff, dropout: float):
        super().__init__()

        # layer 1: d_model features -> d_ff features
        self.layer1 = nn.Linear(d_model, d_ff)

        # layer 2: d_ff features -> d_model features
        self.layer2 = nn.Linear(d_ff, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        
        # implements feed foward network with fully connected layers, ReLU after layer 1
        return self.layer2(self.dropout(F.relu(self.layer1(x))))
    
class AddNorm(nn.Module):

    def __init__(self, d_model, dropout: float):
        super().__init__()

        # normalizes tensor by layers
        self.layer_norm = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer_x):

        # adds x to subsequent output from sublayer and normalizes using post-LN
        return self.layer_norm(x + self.dropout(sublayer_x(x)))
    
class EncoderLayer(nn.Module):

    def __init__(self, multi_head_attn: MultiHeadAttention, feed_fwd: FeedForward, d_model: int, dropout: float):
        super().__init__()
        
        # multi-head attention block
        self.multi_head_attn = multi_head_attn
        self.addnorm_mha = AddNorm(d_model, dropout)

        # feed forward block
        self.feed_fwd = feed_fwd
        self.addnorm_ff = AddNorm(d_model, dropout)


    def forward(self, input, mask = None):

        # multi-head attention sublayer and residual layer
        mha_add_norm = self.addnorm_mha(input, lambda input: self.multi_head_attn(input, input, input, mask))

        # feed forward sublayer and residual layer
        ff_add_norm = self.addnorm_ff(mha_add_norm, lambda x: self.feed_fwd(x))

        return ff_add_norm

class Encoder(nn.Module):

    def __init__(self, d_model: int, layers: nn.ModuleList):
        super().__init__()
        
        self.layers = layers
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask = None):
        
        # passes arguments to the encoder
        for layer in self.layers:
            x = layer(x, mask)
        
        # post-LN normalization is taken care of in Add-Norm
        return x
    
class DecoderLayer(nn.Module):

    def __init__(self, masked_multi_head_attn: MultiHeadAttention, cross_multi_head_attn: MultiHeadAttention, feed_fwd: FeedForward, d_model: int, dropout: float):
        super().__init__()
        
        # masked multi-head attention block
        self.masked_multi_head_attn = masked_multi_head_attn
        self.addnorm_masked_mha = AddNorm(d_model, dropout)

        # cross multi-head attention block
        self.cross_multi_head_attn = cross_multi_head_attn
        self.addnorm_mha = AddNorm(d_model, dropout)

        # feed forward block
        self.feed_fwd = feed_fwd
        self.addnorm_ff = AddNorm(d_model, dropout)


    def forward(self, input, encoder_output, src_mask, tgt_mask):

        # masked multi-head attention sublayer and residual layer
        input = self.addnorm_masked_mha(input, lambda input: self.masked_multi_head_attn(input, input, input, tgt_mask))
        
        # cross multi-head attention sublayer and residual layer
        mha_add_norm = self.addnorm_mha(input, lambda input: self.cross_multi_head_attn(input, encoder_output, encoder_output, src_mask))

        # feed forward sublayer and residual layer
        ff_add_norm = self.addnorm_ff(mha_add_norm, lambda x: self.feed_fwd(x))

        return ff_add_norm

class Decoder(nn.Module):

    def __init__(self, d_model: int, layers: nn.ModuleList):
        super().__init__()
        
        self.layers = layers
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, encoder_output, src_mask = None, tgt_mask = None):
        
        # passes arguments to the encoder
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        
        # post-LN normalization is taken care of in Add-Norm
        return x
    
class PredictionLayer(nn.Module):

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()

        # creates linear layer going from d_model -> vocab_size
        self.predictionLayer = nn.Linear(d_model, vocab_size)

    def forward(self, decoder_output):

        # creates predictions for tokens along the last dimension of the decoder output
        # transformed from size d_model -> vocab_size
        return torch.log_softmax(self.predictionLayer(decoder_output), dim = -1)
    
class Transformer(nn.Module):

    def __init__(self, encoder: Encoder, decoder: Decoder, prediction_layer: PredictionLayer, src_embeddings: Embedding, 
                 tgt_embeddings: Embedding, src_pos_encoding: PositionalEncoding, tgt_pos_encoding: PositionalEncoding):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.prediction_layer = prediction_layer
        self.src_embeddings = src_embeddings
        self.tgt_embeddings = tgt_embeddings
        self.src_pos_encoding = src_pos_encoding
        self.tgt_pos_encoding = tgt_pos_encoding

    def encode(self, src, mask = None):

        # generate source embeddings
        embeddings = self.src_embeddings(src)

        # generate positionally encoded source embeddings
        encoded_embeddings = self.src_pos_encoding(embeddings)

        # pass data into encoder
        encoder_output = self.encoder(encoded_embeddings, mask)

        return encoder_output

    def decode(self, tgt, encoder_output, src_mask = None, tgt_mask = None):

        # generates target embeddings
        embeddings = self.tgt_embeddings(tgt)

        # generate positionally encoded target embeddings
        encoded_embeddings = self.tgt_pos_encoding(embeddings)

        # pass data into decoder
        decoder_output = self.decoder(encoded_embeddings, encoder_output, src_mask, tgt_mask)

        return decoder_output


    def predict(self, decoder_output):

        # uses linear layer to predict next token
        return self.prediction_layer(decoder_output)
    

# AI Generated code on initializing weights
def initialize_weights(module):
    # 1. Initialize Linear Layers (The attention matrices and feed-forward networks)
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        # Safely set biases to exactly zero
        if module.bias is not None:
            nn.init.zeros_(module.bias)
            
    # 2. Initialize Embeddings
    elif isinstance(module, nn.Embedding):
        # Embeddings are often initialized with a normal distribution
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        
    # 3. Initialize Layer Normalization
    elif isinstance(module, nn.LayerNorm):
        # LayerNorm weights act as multipliers, so start them at 1
        nn.init.ones_(module.weight)
        # LayerNorm biases act as shifts, so start them at 0
        nn.init.zeros_(module.bias)


def transformer_init(d_model: int, num_heads: int, d_ff: int, dropout: float, num_encoder_layers: int, 
                     num_decoder_layers: int, src_vocab_size: int, tgt_vocab_size: int, 
                     src_seq_len: int, tgt_seq_len: int):
    
    # initializes embeddings for src and tgt
    src_embeddings = Embedding(d_model, src_vocab_size)
    tgt_embeddings = Embedding(d_model, tgt_vocab_size)

    # initializes positional encoding for src and tgt
    src_pos_encoding = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos_encoding = PositionalEncoding(d_model, tgt_seq_len, dropout)

    # allocates for encoder and decoder sequences
    encoder = []
    decoder = []

    # initializes encoder
    for _ in range(num_encoder_layers):
        multi_head_attn = MultiHeadAttention(d_model, num_heads, dropout)
        feed_fwd = FeedForward(d_model, d_ff, dropout)
        encoder_layer = EncoderLayer(multi_head_attn, feed_fwd, d_model, dropout)
        encoder.append(encoder_layer)
    encoder = Encoder(d_model, nn.ModuleList(encoder))


    # initializes decoder
    for _ in range(num_decoder_layers):
        masked_multi_head_attn = MultiHeadAttention(d_model, num_heads, dropout)
        cross_multi_head_attn = MultiHeadAttention(d_model, num_heads, dropout)
        feed_fwd = FeedForward(d_model, d_ff, dropout)
        decoder_layer = DecoderLayer(masked_multi_head_attn, cross_multi_head_attn, feed_fwd, d_model, dropout)
        decoder.append(decoder_layer)
    decoder = Decoder(d_model, nn.ModuleList(decoder))

    # initializes prediction layer
    prediction_layer = PredictionLayer(d_model, tgt_vocab_size)

    transformer = Transformer(encoder, decoder, prediction_layer, src_embeddings, tgt_embeddings, src_pos_encoding, tgt_pos_encoding)

    transformer.apply(initialize_weights)

    return transformer