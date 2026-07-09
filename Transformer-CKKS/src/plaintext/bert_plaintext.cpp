#include "plaintext/bert_plaintext.hpp"

#include "matrix.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace transformer_ckks::plaintext {
namespace {

std::string join_path(const std::string& directory, const std::string& name) {
    if (directory.empty()) {
        return name;
    }
    const char last = directory[directory.size() - 1];
    if (last == '/' || last == '\\') {
        return directory + name;
    }
    return directory + "/" + name;
}

std::map<std::string, std::string> read_manifest(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open BERT plaintext manifest: " + path);
    }
    std::map<std::string, std::string> fields;
    std::string line;
    while (std::getline(in, line)) {
        const std::size_t comment = line.find('#');
        if (comment != std::string::npos) {
            line.resize(comment);
        }
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            continue;
        }
        const std::size_t last = line.find_last_not_of(" \t\r\n");
        line = line.substr(first, last - first + 1);
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("invalid BERT plaintext manifest line: " + line);
        }
        std::string key = line.substr(0, eq);
        std::string value = line.substr(eq + 1);
        const std::size_t key_first = key.find_first_not_of(" \t\r\n");
        const std::size_t key_last = key.find_last_not_of(" \t\r\n");
        const std::size_t value_first = value.find_first_not_of(" \t\r\n");
        const std::size_t value_last = value.find_last_not_of(" \t\r\n");
        if (key_first == std::string::npos || value_first == std::string::npos) {
            throw std::runtime_error("invalid empty BERT plaintext manifest field");
        }
        key = key.substr(key_first, key_last - key_first + 1);
        value = value.substr(value_first, value_last - value_first + 1);
        fields[key] = value;
    }
    return fields;
}

std::string field_or(const std::map<std::string, std::string>& fields,
                     const std::string& key,
                     const std::string& fallback) {
    const auto it = fields.find(key);
    return it == fields.end() ? fallback : it->second;
}

std::size_t required_size_field(
    const std::map<std::string, std::string>& fields,
    const std::string& key) {
    const auto it = fields.find(key);
    if (it == fields.end()) {
        throw std::runtime_error("missing BERT plaintext manifest field: " + key);
    }
    return static_cast<std::size_t>(std::stoull(it->second));
}

bool bool_field(const std::map<std::string, std::string>& fields,
                const std::string& key,
                bool fallback) {
    std::string value = field_or(fields, key, fallback ? "1" : "0");
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

template <typename T>
std::vector<T> read_binary_vector(const std::string& path, std::size_t count) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "binary vector type must be trivially copyable");
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open BERT plaintext tensor: " + path);
    }
    std::vector<T> values(count);
    if (count != 0) {
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(count * sizeof(T)));
    }
    if (!in) {
        throw std::runtime_error("short BERT plaintext tensor read: " + path);
    }
    char extra = 0;
    if (in.read(&extra, 1)) {
        throw std::runtime_error("BERT plaintext tensor has trailing bytes: " + path);
    }
    return values;
}

std::vector<double> read_f32_vector_as_double(
    const std::string& path,
    std::size_t count) {
    const std::vector<float> values = read_binary_vector<float>(path, count);
    std::vector<double> out(count, 0.0);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = static_cast<double>(values[i]);
    }
    return out;
}

linear::HostMatrix read_f32_matrix_as_double(const std::string& path,
                                             std::size_t rows,
                                             std::size_t cols) {
    const std::vector<double> flat =
        read_f32_vector_as_double(path, rows * cols);
    linear::HostMatrix matrix(rows, std::vector<double>(cols, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            matrix[r][c] = flat[r * cols + c];
        }
    }
    return matrix;
}

std::string encoder_layer_prefix(std::size_t layer) {
    return "encoder_layer_" + std::to_string(layer) + "_";
}

void validate_vector_size(const std::vector<double>& values,
                          std::size_t expected,
                          const char* label) {
    if (values.size() != expected) {
        throw std::invalid_argument(std::string(label) + " size mismatch");
    }
}

void validate_matrix_shape(const linear::HostMatrix& matrix,
                           std::size_t rows,
                           std::size_t cols,
                           const char* label) {
    if (ckks_matrix::row_count(matrix) != rows ||
        ckks_matrix::col_count(matrix) != cols) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
}

double tanh_scalar(double value) {
    return std::tanh(value);
}

}  // namespace

BertPlaintextBundle load_bert_plaintext_bundle(const std::string& directory) {
    const auto fields = read_manifest(join_path(directory, "manifest.txt"));

    BertPlaintextBundle bundle;
    bundle.config.sequence_length =
        required_size_field(fields, "sequence_length");
    bundle.config.hidden_size =
        required_size_field(fields, "hidden_size");
    bundle.config.intermediate_size =
        static_cast<std::size_t>(
            std::stoull(field_or(fields, "intermediate_size", "0")));
    bundle.config.num_hidden_layers =
        static_cast<std::size_t>(
            std::stoull(field_or(fields, "num_hidden_layers", "0")));
    bundle.config.vocab_size =
        required_size_field(fields, "vocab_size");
    bundle.config.max_position_embeddings =
        required_size_field(fields, "max_position_embeddings");
    bundle.config.type_vocab_size =
        required_size_field(fields, "type_vocab_size");
    bundle.config.num_labels =
        static_cast<std::size_t>(std::stoull(field_or(fields, "num_labels", "0")));
    bundle.config.layer_norm_epsilon =
        std::stod(field_or(fields, "layer_norm_epsilon", "1e-12"));
    bundle.config.has_pooler = bool_field(fields, "has_pooler", true);
    bundle.config.has_classifier = bool_field(fields, "has_classifier", false);
    bundle.config.has_encoder = bool_field(fields, "has_encoder", false);

    const std::size_t seq = bundle.config.sequence_length;
    const std::size_t hidden = bundle.config.hidden_size;
    bundle.input.input_ids =
        read_binary_vector<std::int64_t>(join_path(directory, "input_ids.i64.bin"),
                                         seq);
    bundle.input.token_type_ids =
        read_binary_vector<std::int64_t>(
            join_path(directory, "token_type_ids.i64.bin"), seq);
    bundle.input.attention_mask =
        read_binary_vector<std::int64_t>(
            join_path(directory, "attention_mask.i64.bin"), seq);

    bundle.embeddings.word_embeddings =
        read_f32_matrix_as_double(
            join_path(directory, "word_embeddings.f32.bin"),
            bundle.config.vocab_size, hidden);
    bundle.embeddings.position_embeddings =
        read_f32_matrix_as_double(
            join_path(directory, "position_embeddings.f32.bin"),
            bundle.config.max_position_embeddings, hidden);
    bundle.embeddings.token_type_embeddings =
        read_f32_matrix_as_double(
            join_path(directory, "token_type_embeddings.f32.bin"),
            bundle.config.type_vocab_size, hidden);
    bundle.embeddings.layer_norm_gamma =
        read_f32_vector_as_double(
            join_path(directory, "embeddings_layernorm_weight.f32.bin"),
            hidden);
    bundle.embeddings.layer_norm_beta =
        read_f32_vector_as_double(
            join_path(directory, "embeddings_layernorm_bias.f32.bin"),
            hidden);

    if (bundle.config.has_pooler) {
        bundle.pooler.dense_weight =
            read_f32_matrix_as_double(
                join_path(directory, "pooler_dense_weight.f32.bin"),
                hidden, hidden);
        bundle.pooler.dense_bias =
            read_f32_vector_as_double(
                join_path(directory, "pooler_dense_bias.f32.bin"),
                hidden);
    }
    if (bundle.config.has_classifier) {
        bundle.classifier.weight =
            read_f32_matrix_as_double(
                join_path(directory, "classifier_weight.f32.bin"),
                bundle.config.num_labels, hidden);
        bundle.classifier.bias =
            read_f32_vector_as_double(
                join_path(directory, "classifier_bias.f32.bin"),
                bundle.config.num_labels);
    }
    if (bundle.config.has_encoder) {
        if (bundle.config.intermediate_size == 0 ||
            bundle.config.num_hidden_layers == 0) {
            throw std::runtime_error(
                "BERT plaintext encoder manifest is missing layer dimensions");
        }
        const std::size_t intermediate = bundle.config.intermediate_size;
        bundle.encoder_layers.resize(bundle.config.num_hidden_layers);
        for (std::size_t layer = 0; layer < bundle.encoder_layers.size();
             ++layer) {
            const std::string prefix = encoder_layer_prefix(layer);
            BertPlaintextEncoderLayer& dst = bundle.encoder_layers[layer];
            dst.qkv_weights.q_transposed =
                read_f32_matrix_as_double(
                    join_path(directory, prefix + "query_weight.f32.bin"),
                    hidden, hidden);
            dst.query_bias =
                read_f32_vector_as_double(
                    join_path(directory, prefix + "query_bias.f32.bin"),
                    hidden);
            dst.qkv_weights.k_transposed =
                read_f32_matrix_as_double(
                    join_path(directory, prefix + "key_weight.f32.bin"),
                    hidden, hidden);
            dst.key_bias =
                read_f32_vector_as_double(
                    join_path(directory, prefix + "key_bias.f32.bin"),
                    hidden);
            dst.qkv_weights.v_transposed =
                read_f32_matrix_as_double(
                    join_path(directory, prefix + "value_weight.f32.bin"),
                    hidden, hidden);
            dst.value_bias =
                read_f32_vector_as_double(
                    join_path(directory, prefix + "value_bias.f32.bin"),
                    hidden);

            dst.attention_output_weight_transposed =
                read_f32_matrix_as_double(
                    join_path(directory,
                              prefix + "attention_output_dense_weight.f32.bin"),
                    hidden, hidden);
            dst.attention_output_bias =
                read_f32_vector_as_double(
                    join_path(directory,
                              prefix + "attention_output_dense_bias.f32.bin"),
                    hidden);
            dst.attention_layer_norm_gamma =
                read_f32_vector_as_double(
                    join_path(directory,
                              prefix + "attention_output_layernorm_weight.f32.bin"),
                    hidden);
            dst.attention_layer_norm_beta =
                read_f32_vector_as_double(
                    join_path(directory,
                              prefix + "attention_output_layernorm_bias.f32.bin"),
                    hidden);

            dst.intermediate_weight_transposed =
                read_f32_matrix_as_double(
                    join_path(directory,
                              prefix + "intermediate_dense_weight.f32.bin"),
                    intermediate, hidden);
            dst.intermediate_bias =
                read_f32_vector_as_double(
                    join_path(directory,
                              prefix + "intermediate_dense_bias.f32.bin"),
                    intermediate);

            dst.output_weight_transposed =
                read_f32_matrix_as_double(
                    join_path(directory, prefix + "output_dense_weight.f32.bin"),
                    hidden, intermediate);
            dst.output_bias =
                read_f32_vector_as_double(
                    join_path(directory, prefix + "output_dense_bias.f32.bin"),
                    hidden);
            dst.output_layer_norm_gamma =
                read_f32_vector_as_double(
                    join_path(directory, prefix + "output_layernorm_weight.f32.bin"),
                    hidden);
            dst.output_layer_norm_beta =
                read_f32_vector_as_double(
                    join_path(directory, prefix + "output_layernorm_bias.f32.bin"),
                    hidden);
        }
    }
    return bundle;
}

bool attention_mask_all_ones(const BertPlaintextInput& input) {
    for (std::int64_t value : input.attention_mask) {
        if (value != 1) {
            return false;
        }
    }
    return true;
}

linear::HostMatrix bert_embedding_output_transposed(
    const BertPlaintextBundle& bundle) {
    const auto& config = bundle.config;
    const std::size_t seq = config.sequence_length;
    const std::size_t hidden = config.hidden_size;

    if (bundle.input.input_ids.size() != seq ||
        bundle.input.token_type_ids.size() != seq ||
        bundle.input.attention_mask.size() != seq) {
        throw std::invalid_argument("BERT plaintext input length mismatch");
    }
    validate_vector_size(bundle.embeddings.layer_norm_gamma, hidden,
                         "BERT embedding LayerNorm gamma");
    validate_vector_size(bundle.embeddings.layer_norm_beta, hidden,
                         "BERT embedding LayerNorm beta");

    linear::HostMatrix output(hidden, std::vector<double>(seq, 0.0));
    std::vector<double> token(hidden, 0.0);
    for (std::size_t pos = 0; pos < seq; ++pos) {
        const std::int64_t token_id = bundle.input.input_ids[pos];
        const std::int64_t token_type_id = bundle.input.token_type_ids[pos];
        if (token_id < 0 ||
            static_cast<std::size_t>(token_id) >= config.vocab_size) {
            throw std::out_of_range("BERT input token id is out of range");
        }
        if (token_type_id < 0 ||
            static_cast<std::size_t>(token_type_id) >= config.type_vocab_size) {
            throw std::out_of_range("BERT token type id is out of range");
        }
        if (pos >= config.max_position_embeddings) {
            throw std::out_of_range("BERT position id is out of range");
        }

        double mean = 0.0;
        for (std::size_t h = 0; h < hidden; ++h) {
            token[h] =
                bundle.embeddings.word_embeddings[static_cast<std::size_t>(token_id)][h] +
                bundle.embeddings.position_embeddings[pos][h] +
                bundle.embeddings.token_type_embeddings[
                    static_cast<std::size_t>(token_type_id)][h];
            mean += token[h];
        }
        mean /= static_cast<double>(hidden);

        double variance = 0.0;
        for (std::size_t h = 0; h < hidden; ++h) {
            const double centered = token[h] - mean;
            variance += centered * centered;
        }
        variance /= static_cast<double>(hidden);
        const double denom = std::sqrt(variance + config.layer_norm_epsilon);

        for (std::size_t h = 0; h < hidden; ++h) {
            output[h][pos] =
                bundle.embeddings.layer_norm_gamma[h] *
                    (token[h] - mean) / denom +
                bundle.embeddings.layer_norm_beta[h];
        }
    }
    return output;
}

std::vector<double> bert_pooler_output(
    const BertPlaintextBundle& bundle,
    const linear::HostMatrix& encoder_output_transposed) {
    const auto& config = bundle.config;
    if (!config.has_pooler) {
        throw std::invalid_argument("BERT plaintext bundle has no pooler");
    }
    validate_matrix_shape(encoder_output_transposed, config.hidden_size,
                          config.sequence_length,
                          "BERT pooler encoder output");
    validate_matrix_shape(bundle.pooler.dense_weight, config.hidden_size,
                          config.hidden_size, "BERT pooler weight");
    validate_vector_size(bundle.pooler.dense_bias, config.hidden_size,
                         "BERT pooler bias");

    std::vector<double> pooled(config.hidden_size, 0.0);
    for (std::size_t out = 0; out < config.hidden_size; ++out) {
        double value = bundle.pooler.dense_bias[out];
        for (std::size_t in = 0; in < config.hidden_size; ++in) {
            value += bundle.pooler.dense_weight[out][in] *
                     encoder_output_transposed[in][0];
        }
        pooled[out] = tanh_scalar(value);
    }
    return pooled;
}

std::vector<double> bert_classifier_logits(
    const BertPlaintextBundle& bundle,
    const std::vector<double>& pooled_output) {
    const auto& config = bundle.config;
    if (!config.has_classifier) {
        throw std::invalid_argument("BERT plaintext bundle has no classifier");
    }
    validate_vector_size(pooled_output, config.hidden_size,
                         "BERT classifier pooled input");
    validate_matrix_shape(bundle.classifier.weight, config.num_labels,
                          config.hidden_size, "BERT classifier weight");
    validate_vector_size(bundle.classifier.bias, config.num_labels,
                         "BERT classifier bias");

    std::vector<double> logits(config.num_labels, 0.0);
    for (std::size_t label = 0; label < config.num_labels; ++label) {
        double value = bundle.classifier.bias[label];
        for (std::size_t h = 0; h < config.hidden_size; ++h) {
            value += bundle.classifier.weight[label][h] * pooled_output[h];
        }
        logits[label] = value;
    }
    return logits;
}

double vector_checksum(const std::vector<double>& values) {
    long double checksum = 0.0L;
    for (double value : values) {
        checksum += value;
    }
    return static_cast<double>(checksum);
}

double vector_l2_norm(const std::vector<double>& values) {
    long double sum_sq = 0.0L;
    for (double value : values) {
        sum_sq += static_cast<long double>(value) * value;
    }
    return std::sqrt(static_cast<double>(sum_sq));
}

double vector_max_abs(const std::vector<double>& values) {
    double max_abs = 0.0;
    for (double value : values) {
        max_abs = std::max(max_abs, std::abs(value));
    }
    return max_abs;
}

}  // namespace transformer_ckks::plaintext
