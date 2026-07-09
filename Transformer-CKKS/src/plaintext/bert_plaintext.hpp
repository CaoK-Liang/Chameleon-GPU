#pragma once

#include "linear/mpc_types.hpp"
#include "linear/linear_QKV.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace transformer_ckks::plaintext {

struct BertPlaintextConfig {
    std::size_t sequence_length = 0;
    std::size_t hidden_size = 0;
    std::size_t intermediate_size = 0;
    std::size_t num_hidden_layers = 0;
    std::size_t vocab_size = 0;
    std::size_t max_position_embeddings = 0;
    std::size_t type_vocab_size = 0;
    std::size_t num_labels = 0;
    double layer_norm_epsilon = 1e-12;
    bool has_pooler = false;
    bool has_classifier = false;
    bool has_encoder = false;
};

struct BertPlaintextInput {
    std::vector<std::int64_t> input_ids;
    std::vector<std::int64_t> token_type_ids;
    std::vector<std::int64_t> attention_mask;
};

struct BertPlaintextEmbeddings {
    linear::HostMatrix word_embeddings;
    linear::HostMatrix position_embeddings;
    linear::HostMatrix token_type_embeddings;
    std::vector<double> layer_norm_gamma;
    std::vector<double> layer_norm_beta;
};

struct BertPlaintextPooler {
    linear::HostMatrix dense_weight;
    std::vector<double> dense_bias;
};

struct BertPlaintextClassifier {
    linear::HostMatrix weight;
    std::vector<double> bias;
};

struct BertPlaintextEncoderLayer {
    linear::LinearQkvWeights qkv_weights;
    std::vector<double> query_bias;
    std::vector<double> key_bias;
    std::vector<double> value_bias;

    linear::HostMatrix attention_output_weight_transposed;
    std::vector<double> attention_output_bias;
    std::vector<double> attention_layer_norm_gamma;
    std::vector<double> attention_layer_norm_beta;

    linear::HostMatrix intermediate_weight_transposed;
    std::vector<double> intermediate_bias;

    linear::HostMatrix output_weight_transposed;
    std::vector<double> output_bias;
    std::vector<double> output_layer_norm_gamma;
    std::vector<double> output_layer_norm_beta;
};

struct BertPlaintextBundle {
    BertPlaintextConfig config;
    BertPlaintextInput input;
    BertPlaintextEmbeddings embeddings;
    std::vector<BertPlaintextEncoderLayer> encoder_layers;
    BertPlaintextPooler pooler;
    BertPlaintextClassifier classifier;
};

BertPlaintextBundle load_bert_plaintext_bundle(const std::string& directory);

bool attention_mask_all_ones(const BertPlaintextInput& input);

linear::HostMatrix bert_embedding_output_transposed(
    const BertPlaintextBundle& bundle);

std::vector<double> bert_pooler_output(
    const BertPlaintextBundle& bundle,
    const linear::HostMatrix& encoder_output_transposed);

std::vector<double> bert_classifier_logits(
    const BertPlaintextBundle& bundle,
    const std::vector<double>& pooled_output);

double vector_checksum(const std::vector<double>& values);
double vector_l2_norm(const std::vector<double>& values);
double vector_max_abs(const std::vector<double>& values);

}  // namespace transformer_ckks::plaintext
