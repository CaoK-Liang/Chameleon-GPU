#define main demo_encoder_layer_single_main
#include "demo_encoder_layer.cpp"
#undef main

#include "runtime/two_party_share_refresh.hpp"
#if !HIPPO_ENABLE_SEAL_COMPAT && HIPPO_ENABLE_PHANTOM
#include "phantom_gpu_ckks_backend.hpp"
#endif

#include <utility>

namespace {

void add_aggregate_stage(std::vector<StageSummary>& stages,
                         const std::string& name,
                         double ms,
                         std::uint64_t comm_bytes) {
    for (auto& stage : stages) {
        if (stage.name == name) {
            stage.ms += ms;
            stage.comm_bytes += comm_bytes;
            return;
        }
    }
    stages.push_back({name, ms, comm_bytes});
}

std::uint64_t sum_stage_comm(const std::vector<StageSummary>& stages) {
    std::uint64_t total = 0;
    for (const auto& stage : stages) {
        total += stage.comm_bytes;
    }
    return total;
}

double sum_stage_ms(const std::vector<StageSummary>& stages) {
    double total = 0.0;
    for (const auto& stage : stages) {
        total += stage.ms;
    }
    return total;
}

linear::MpcMatrixShares refresh_wrapped_matrix_two_party(
    runtime::TwoPartyRuntime* two_party,
    const linear::MpcMatrixShares& shares,
    std::uint64_t seed,
    double mask_amplitude,
    double wrap_period,
    double wrap_threshold,
    double& refresh_ms,
    std::uint64_t& refresh_comm_bytes) {
    runtime::MatrixShareRefreshResult refreshed =
        runtime::refresh_matrix_shares_two_party(
            two_party, shares, seed, mask_amplitude,
            wrap_period, wrap_threshold);
    refresh_ms = refreshed.wall_ms;
    refresh_comm_bytes = refreshed.comm_bytes;
    return std::move(refreshed.shares);
}

#if !HIPPO_ENABLE_SEAL_COMPAT
struct NoSealBackendSetup {
    ckks_matrix::NativeGpuCkksBackend backend;
    std::vector<int> secret_values;
#if HIPPO_ENABLE_PHANTOM
    std::shared_ptr<ckks_matrix::phantom_runtime::PhantomCkksRuntime>
        phantom_runtime;
    std::vector<std::uint8_t> serialized_secret_key;
#endif

    NoSealBackendSetup(
        ckks_matrix::NativeGpuCkksBackend runtime_backend,
        std::vector<int> recovered_secret_values
#if HIPPO_ENABLE_PHANTOM
        ,
        std::shared_ptr<ckks_matrix::phantom_runtime::PhantomCkksRuntime>
            phantom,
        std::vector<std::uint8_t> secret_payload
#endif
        )
        : backend(std::move(runtime_backend)),
          secret_values(std::move(recovered_secret_values))
#if HIPPO_ENABLE_PHANTOM
          ,
          phantom_runtime(std::move(phantom)),
          serialized_secret_key(std::move(secret_payload))
#endif
    {}
};

NoSealBackendSetup make_no_seal_backend_setup(
    runtime::TwoPartyRuntime* two_party,
    std::size_t poly_modulus_degree,
    const std::vector<int>& coeff_modulus_bits,
    std::uint64_t secret_seed) {
#if HIPPO_ENABLE_PHANTOM
    ckks_matrix::phantom_runtime::PhantomCkksParameters parameters;
    parameters.poly_modulus_degree = poly_modulus_degree;
    parameters.coeff_modulus_bits = coeff_modulus_bits;
    parameters.coeff_modulus_bits.push_back(coeff_modulus_bits.back());
    parameters.special_modulus_size = 1;
    parameters.generate_public_key = false;
    parameters.generate_evaluation_keys = false;

    if (two_party && two_party->enabled() && !two_party->is_alice()) {
        std::vector<std::uint8_t> payload = two_party->recv_bytes();
        auto bundle =
            ckks_matrix::phantom_runtime::make_phantom_sourced_native_gpu_backend(
                parameters, payload);
        return NoSealBackendSetup(
            std::move(bundle.backend), std::move(bundle.secret_values),
            std::move(bundle.phantom_runtime),
            std::move(bundle.serialized_secret_key));
    }

    auto bundle =
        ckks_matrix::phantom_runtime::make_phantom_sourced_native_gpu_backend(
            parameters);
    if (two_party && two_party->enabled()) {
        two_party->send_bytes(bundle.serialized_secret_key);
    }
    return NoSealBackendSetup(
        std::move(bundle.backend), std::move(bundle.secret_values),
        std::move(bundle.phantom_runtime),
        std::move(bundle.serialized_secret_key));
#else
    std::vector<int> secret_values =
        runtime::make_no_seal_secret_values(
            poly_modulus_degree, secret_seed);
    ckks_matrix::NativeGpuCkksBackend backend =
        runtime::make_no_seal_native_gpu_backend_from_secret(
            poly_modulus_degree, coeff_modulus_bits, secret_values);
    return NoSealBackendSetup(std::move(backend), std::move(secret_values));
#endif
}
#endif

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string model = arg_value(argc, argv, "--model=", "bert-large");
        const std::size_t seq =
            static_cast<std::size_t>(std::stoull(arg_value(argc, argv, "--seq=", "128")));
        if (model == "bert-base") {
            if (seq != 64 && seq != 128) {
                throw std::invalid_argument(
                    "demo_encoder_24layer supports bert-base --seq=64 or --seq=128");
            }
        } else if (model == "bert-large") {
            if (seq != 128) {
                throw std::invalid_argument(
                    "demo_encoder_24layer supports bert-large --seq=128");
            }
        } else {
            throw std::invalid_argument(
                "--model must be bert-large or bert-base");
        }
        const std::string default_layers =
            model == "bert-base" ? "12" : "24";
        const std::size_t layers =
            static_cast<std::size_t>(
                std::stoull(arg_value(argc, argv, "--layers=", default_layers)));
        if (layers == 0) {
            throw std::invalid_argument("--layers must be positive");
        }

        const std::string legacy_threads =
            arg_value(argc, argv, "--threads=", "");
        const int he_threads = parse_positive_thread_arg(
            argc, argv, "--he-threads=",
            legacy_threads.empty() ? "64" : legacy_threads,
            64, "HE threads");
        const int mpc_threads = parse_positive_thread_arg(
            argc, argv, "--mpc-threads=",
            legacy_threads.empty() ? "32" : legacy_threads,
            32, "MPC threads");
        const bool verbose = has_arg(argc, argv, "--verbose");
        const runtime::TwoPartyConfig two_party_config =
            runtime::parse_two_party_config(argc, argv);
        std::unique_ptr<runtime::TwoPartyRuntime> two_party;
        if (two_party_config.enabled) {
            two_party = std::make_unique<runtime::TwoPartyRuntime>(two_party_config);
        }
        runtime::ScopedActiveRuntime active_runtime(two_party.get());

        const bool qkv_stack_fusion =
            !has_arg(argc, argv, "--no-qkv-stack-fusion");
        const bool qkv_parallel =
            !qkv_stack_fusion && !two_party &&
            has_arg(argc, argv, "--parallel-qkv") &&
            !has_arg(argc, argv, "--no-parallel-qkv");
        const int qkv_projection_threads = parse_positive_thread_arg(
            argc, argv, "--qkv-projection-threads=",
            std::to_string(qkv_parallel
                ? std::max(1, he_threads / 3)
                : he_threads),
            he_threads, "QKV projection threads");
#if defined(_OPENMP)
        omp_set_dynamic(0);
        omp_set_num_threads(he_threads);
        omp_set_max_active_levels(2);
#endif

        linear::LinearQkvConfig qkv_config;
        linear::LinearScoreConfig score_config;
        nolinear::EustonSoftmaxConfig softmax_config;
        linear::AttentionHeadConfig attention_config;
        linear::MultiHeadAttentionConfig mha_config;
        nolinear::EustonLayerNormConfig layernorm_config;
        linear::LinearFc1Config fc1_config;
        nolinear::MoaiGeluConfig gelu_config;
        linear::LinearFc2Config fc2_config;

        if (model == "bert-base") {
            if (seq == 64) {
                qkv_config = linear::bert_base_64_config();
                score_config = linear::bert_base_64_score_config();
                softmax_config = nolinear::bert_base_64_euston_softmax_config();
                attention_config = linear::bert_base_64_attention_head_config();
                mha_config = linear::bert_base_64_multi_head_attention_config();
                layernorm_config = nolinear::bert_base_64_euston_layernorm_config();
                fc1_config = linear::bert_base_64_linear_fc1_config();
                gelu_config = nolinear::bert_base_64_moai_gelu_config();
                fc2_config = linear::bert_base_64_linear_fc2_config();
            } else {
                qkv_config = linear::bert_base_128_config();
                score_config = linear::bert_base_128_score_config();
                softmax_config = nolinear::bert_base_128_euston_softmax_config();
                attention_config = linear::bert_base_128_attention_head_config();
                mha_config = linear::bert_base_128_multi_head_attention_config();
                layernorm_config = nolinear::bert_base_128_euston_layernorm_config();
                fc1_config = linear::bert_base_128_linear_fc1_config();
                gelu_config = nolinear::bert_base_128_moai_gelu_config();
                fc2_config = linear::bert_base_128_linear_fc2_config();
            }
        } else {
            qkv_config = linear::bert_large_128_config();
            score_config = linear::bert_large_128_score_config();
            softmax_config = nolinear::bert_large_128_euston_softmax_config();
            attention_config = linear::bert_large_128_attention_head_config();
            mha_config = linear::bert_large_128_multi_head_attention_config();
            layernorm_config = nolinear::bert_large_128_euston_layernorm_config();
            fc1_config = linear::bert_large_128_linear_fc1_config();
            gelu_config = nolinear::bert_large_128_moai_gelu_config();
            fc2_config = linear::bert_large_128_linear_fc2_config();
        }

        qkv_config.branch_threads = qkv_projection_threads;
        qkv_config.branch_openmp = qkv_projection_threads > 1;
        qkv_config.parallel_projections = qkv_parallel;
        qkv_config.stack_fusion = qkv_stack_fusion;

        score_config.sinc_pack_column_threads = mpc_threads;
        const std::string score_sinc_variant =
            arg_value(argc, argv, "--score-sinc-variant=", "4096_32");

        softmax_config.he_threads = he_threads;
        softmax_config.mpc_threads = mpc_threads;
        softmax_config.attention_score_scale = 1.0 / std::sqrt(
            static_cast<double>(score_config.head_dim));
        softmax_config.public_exp_shift = 4.0;

        attention_config.sinc_pack_column_threads = mpc_threads;
        apply_score_attention_sinc_variant(
            score_sinc_variant, score_config, attention_config);

        mha_config.branch_threads = he_threads;
        mha_config.branch_openmp = he_threads > 1;

        layernorm_config.he_threads = he_threads;
        layernorm_config.mpc_threads = mpc_threads;
        layernorm_config.use_euston_scale_metadata_tricks =
            !has_arg(argc, argv, "--no-layernorm-scale-metadata-tricks");
        const double layernorm_calibration_cap = std::stod(
            arg_value(argc, argv, "--layernorm-calibration-cap=", "1024.0"));
        if (layernorm_calibration_cap < 0.0) {
            throw std::invalid_argument(
                "--layernorm-calibration-cap must be non-negative");
        }

        fc1_config.branch_threads = he_threads;
        fc1_config.branch_openmp = he_threads > 1;

        gelu_config.he_threads = he_threads;
        gelu_config.mpc_threads = mpc_threads;

        fc2_config.branch_threads = he_threads;
        fc2_config.branch_openmp = he_threads > 1;

        std::cout << "demo_encoder_24layer: model=" << model
                  << " seq=" << seq
                  << " layers=" << layers
                  << " hidden=" << qkv_config.hidden_size
                  << " intermediate=" << fc1_config.intermediate_size
                  << " heads=" << score_config.num_heads
                  << " he_threads=" << he_threads
                  << " mpc_threads=" << mpc_threads
                  << " qkv_stack_fusion="
                  << (qkv_stack_fusion ? "true" : "false")
                  << " qkv_parallel=" << (qkv_parallel ? "true" : "false")
                  << " qkv_projection_threads=" << qkv_projection_threads
                  << " softmax=softmax_euston_mpc"
                  << " layernorm_scale_metadata_tricks="
                  << (layernorm_config.use_euston_scale_metadata_tricks
                          ? "true" : "false")
                  << " layernorm_calibration_cap="
                  << layernorm_calibration_cap
                  << " score_sinc_variant=" << score_sinc_variant
                  << " two_party="
                  << (two_party ? runtime::party_name(two_party->party())
                                : "disabled")
                  << " patched_seal="
#if defined(TRANSFORMER_CKKS_USE_EUSTON_SEAL_BS)
                  << "true"
#else
                  << "false"
#endif
                  << '\n';

        const auto setup_start = Clock::now();
#if HIPPO_ENABLE_SEAL_COMPAT
        seal::SEALContext qkv_context = linear::make_linear_qkv_context(qkv_config);
        seal::KeyGenerator qkv_keygen(qkv_context);
        seal::SecretKey qkv_secret_key = qkv_keygen.secret_key();
        seal::PublicKey qkv_public_key;
        qkv_keygen.create_public_key(qkv_public_key);
        auto qkv_modpack_keys =
            linear::create_linear_qkv_modpack_keys(
                qkv_context, qkv_secret_key, qkv_config);
        runtime::sync_seal_object_from_alice(two_party.get(), qkv_context,
                                             qkv_public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), qkv_context,
                                             qkv_modpack_keys);

        seal::SEALContext score_context =
            linear::make_linear_score_context(score_config);
        seal::KeyGenerator score_keygen(score_context);
        seal::SecretKey score_secret_key = score_keygen.secret_key();
        seal::PublicKey score_public_key;
        score_keygen.create_public_key(score_public_key);
        seal::GaloisKeys score_galois_keys;
        seal::RelinKeys score_relin_keys;
        linear::create_linear_score_keys(score_context, score_keygen,
                                         score_config, score_galois_keys,
                                         score_relin_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), score_context,
                                             score_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), score_context,
                                             score_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), score_context,
                                             score_relin_keys);

        seal::SEALContext softmax_context =
            nolinear::make_euston_softmax_context(softmax_config);
        seal::KeyGenerator softmax_keygen(softmax_context);
        seal::SecretKey softmax_secret_key = softmax_keygen.secret_key();
        seal::PublicKey softmax_public_key;
        softmax_keygen.create_public_key(softmax_public_key);
        seal::GaloisKeys softmax_galois_keys;
        seal::RelinKeys softmax_relin_keys;
        nolinear::create_euston_softmax_keys(
            softmax_context, softmax_keygen, softmax_galois_keys,
            softmax_relin_keys, softmax_config);
        runtime::sync_seal_object_from_alice(two_party.get(), softmax_context,
                                             softmax_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), softmax_context,
                                             softmax_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), softmax_context,
                                             softmax_relin_keys);

        seal::SEALContext attention_context =
            linear::make_attention_head_context(attention_config);
        seal::KeyGenerator attention_keygen(attention_context);
        seal::SecretKey attention_secret_key = attention_keygen.secret_key();
        seal::PublicKey attention_public_key;
        attention_keygen.create_public_key(attention_public_key);
        seal::GaloisKeys attention_galois_keys;
        seal::RelinKeys attention_relin_keys;
        linear::create_attention_head_keys(attention_context, attention_keygen,
                                           attention_config, attention_galois_keys,
                                           attention_relin_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), attention_context,
                                             attention_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), attention_context,
                                             attention_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), attention_context,
                                             attention_relin_keys);

        seal::SEALContext mha_context =
            linear::make_multi_head_attention_context(mha_config);
        seal::KeyGenerator mha_keygen(mha_context);
        seal::SecretKey mha_secret_key = mha_keygen.secret_key();
        seal::PublicKey mha_public_key;
        mha_keygen.create_public_key(mha_public_key);
        auto mha_modpack_keys =
            linear::create_multi_head_attention_modpack_keys(
                mha_context, mha_secret_key, mha_config);
        runtime::sync_seal_object_from_alice(two_party.get(), mha_context,
                                             mha_public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), mha_context,
                                             mha_modpack_keys);

        seal::SEALContext layernorm_context =
            nolinear::make_euston_layernorm_context(layernorm_config);
        seal::KeyGenerator layernorm_keygen(layernorm_context);
        seal::SecretKey layernorm_secret_key = layernorm_keygen.secret_key();
        seal::PublicKey layernorm_public_key;
        layernorm_keygen.create_public_key(layernorm_public_key);
        seal::GaloisKeys layernorm_galois_keys;
        seal::RelinKeys layernorm_relin_keys;
        nolinear::create_euston_layernorm_keys(
            layernorm_context, layernorm_keygen, layernorm_galois_keys,
            layernorm_relin_keys, layernorm_config);
        runtime::sync_seal_object_from_alice(two_party.get(), layernorm_context,
                                             layernorm_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), layernorm_context,
                                             layernorm_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), layernorm_context,
                                             layernorm_relin_keys);

        seal::SEALContext fc1_context =
            linear::make_linear_fc1_context(fc1_config);
        seal::KeyGenerator fc1_keygen(fc1_context);
        seal::SecretKey fc1_secret_key = fc1_keygen.secret_key();
        seal::PublicKey fc1_public_key;
        fc1_keygen.create_public_key(fc1_public_key);
        auto fc1_modpack_keys =
            linear::create_linear_fc1_modpack_keys(
                fc1_context, fc1_secret_key, fc1_config);
        runtime::sync_seal_object_from_alice(two_party.get(), fc1_context,
                                             fc1_public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), fc1_context,
                                             fc1_modpack_keys);

        seal::SEALContext gelu_context =
            nolinear::make_moai_gelu_context(gelu_config);
        seal::KeyGenerator gelu_keygen(gelu_context);
        seal::SecretKey gelu_secret_key = gelu_keygen.secret_key();
        seal::PublicKey gelu_public_key;
        gelu_keygen.create_public_key(gelu_public_key);
        seal::GaloisKeys gelu_galois_keys;
        seal::RelinKeys gelu_relin_keys;
        nolinear::create_moai_gelu_keys(gelu_context, gelu_keygen,
                                        gelu_galois_keys, gelu_relin_keys,
                                        gelu_config);
        runtime::sync_seal_object_from_alice(two_party.get(), gelu_context,
                                             gelu_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), gelu_context,
                                             gelu_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), gelu_context,
                                             gelu_relin_keys);

        seal::SEALContext fc2_context =
            linear::make_linear_fc2_context(fc2_config);
        seal::KeyGenerator fc2_keygen(fc2_context);
        seal::SecretKey fc2_secret_key = fc2_keygen.secret_key();
        seal::PublicKey fc2_public_key;
        fc2_keygen.create_public_key(fc2_public_key);
        auto fc2_modpack_keys =
            linear::create_linear_fc2_modpack_keys(
                fc2_context, fc2_secret_key, fc2_config);
        runtime::sync_seal_object_from_alice(two_party.get(), fc2_context,
                                             fc2_public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), fc2_context,
                                             fc2_modpack_keys);
#else
        const std::uint64_t qkv_secret_seed =
            qkv_config.mask_seed ^ 0x51564b5f4e534cULL;
        const std::uint64_t score_secret_seed =
            score_config.mask_seed ^ 0x53434f52454e534cULL;
        const std::uint64_t softmax_secret_seed =
            0x534f46544e534cULL;
        const std::uint64_t attention_secret_seed =
            attention_config.mask_seed ^ 0x4154544e4e534cULL;
        const std::uint64_t mha_secret_seed =
            mha_config.mask_seed ^ 0x4d48414e534cULL;
        const std::uint64_t layernorm_secret_seed =
            layernorm_config.mask_seed ^ 0x4c4e4e534cULL;
        const std::uint64_t fc1_secret_seed =
            fc1_config.mask_seed ^ 0x4643314e534cULL;
        const std::uint64_t gelu_secret_seed =
            gelu_config.mask_seed ^ 0x47454c554e534cULL;
        const std::uint64_t fc2_secret_seed =
            fc2_config.mask_seed ^ 0x4643324e534cULL;
        auto qkv_setup = make_no_seal_backend_setup(
            two_party.get(), qkv_config.poly_modulus_degree,
            qkv_config.coeff_modulus_bits, qkv_secret_seed);
        auto score_setup = make_no_seal_backend_setup(
            two_party.get(), score_config.poly_modulus_degree,
            score_config.coeff_modulus_bits, score_secret_seed);
        auto softmax_setup = make_no_seal_backend_setup(
            two_party.get(), softmax_config.poly_modulus_degree,
            softmax_config.coeff_modulus_bits, softmax_secret_seed);
        auto attention_setup = make_no_seal_backend_setup(
            two_party.get(), attention_config.poly_modulus_degree,
            attention_config.coeff_modulus_bits, attention_secret_seed);
        auto mha_setup = make_no_seal_backend_setup(
            two_party.get(), mha_config.poly_modulus_degree,
            mha_config.coeff_modulus_bits, mha_secret_seed);
        auto layernorm_setup = make_no_seal_backend_setup(
            two_party.get(), layernorm_config.poly_modulus_degree,
            layernorm_config.coeff_modulus_bits, layernorm_secret_seed);
        auto fc1_setup = make_no_seal_backend_setup(
            two_party.get(), fc1_config.poly_modulus_degree,
            fc1_config.coeff_modulus_bits, fc1_secret_seed);
        auto gelu_setup = make_no_seal_backend_setup(
            two_party.get(), gelu_config.poly_modulus_degree,
            gelu_config.coeff_modulus_bits, gelu_secret_seed);
        auto fc2_setup = make_no_seal_backend_setup(
            two_party.get(), fc2_config.poly_modulus_degree,
            fc2_config.coeff_modulus_bits, fc2_secret_seed);

        auto& qkv_context = qkv_setup.backend;
        auto& score_context = score_setup.backend;
        auto& softmax_context = softmax_setup.backend;
        auto& attention_context = attention_setup.backend;
        auto& mha_context = mha_setup.backend;
        auto& layernorm_context = layernorm_setup.backend;
        auto& fc1_context = fc1_setup.backend;
        auto& gelu_context = gelu_setup.backend;
        auto& fc2_context = fc2_setup.backend;
        const auto& qkv_secret_values = qkv_setup.secret_values;
        const auto& score_secret_values = score_setup.secret_values;
        const auto& softmax_secret_values = softmax_setup.secret_values;
        const auto& attention_secret_values = attention_setup.secret_values;
        const auto& mha_secret_values = mha_setup.secret_values;
        const auto& layernorm_secret_values = layernorm_setup.secret_values;
        const auto& fc1_secret_values = fc1_setup.secret_values;
        const auto& gelu_secret_values = gelu_setup.secret_values;
        const auto& fc2_secret_values = fc2_setup.secret_values;
        linear::LinearQkvKeyBundle qkv_modpack_keys{
            runtime::make_no_seal_modpack_switching_keys(
                qkv_context, linear::rows_per_ciphertext(qkv_config),
                qkv_secret_values,
                qkv_config.mask_seed ^ 0x514b564d504bULL)};
        linear::LinearScoreKeyBundle score_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                score_context, linear::linear_score_galois_elts(score_config),
                score_secret_values,
                score_config.mask_seed ^ 0x53434f524b4559ULL)};
        nolinear::EustonSoftmaxKeyBundle softmax_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                softmax_context,
                nolinear::euston_softmax_galois_elts(softmax_config),
                softmax_secret_values,
                0x534f46544b4559ULL)};
        linear::AttentionHeadKeyBundle attention_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                attention_context,
                linear::attention_head_galois_elts(attention_config),
                attention_secret_values,
                attention_config.mask_seed ^ 0x4154544b4559ULL)};
        linear::MultiHeadAttentionKeyBundle mha_modpack_keys{
            runtime::make_no_seal_modpack_switching_keys(
                mha_context,
                linear::multi_head_attention_rows_per_ciphertext(mha_config),
                mha_secret_values,
                mha_config.mask_seed ^ 0x4d48414d504bULL)};
        nolinear::EustonLayerNormKeyBundle layernorm_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                layernorm_context,
                nolinear::euston_layernorm_galois_elts(layernorm_config),
                layernorm_secret_values,
                layernorm_config.mask_seed ^ 0x4c4e4b4559ULL)};
        linear::LinearFc1KeyBundle fc1_modpack_keys{
            runtime::make_no_seal_modpack_switching_keys(
                fc1_context, linear::linear_fc1_rows_per_ciphertext(fc1_config),
                fc1_secret_values,
                fc1_config.mask_seed ^ 0x4643314d504bULL)};
        nolinear::MoaiGeluKeyBundle gelu_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                gelu_context, {}, gelu_secret_values,
                gelu_config.mask_seed ^ 0x47454c554b4559ULL)};
        linear::LinearFc2KeyBundle fc2_modpack_keys{
            runtime::make_no_seal_modpack_switching_keys(
                fc2_context, linear::linear_fc2_rows_per_ciphertext(fc2_config),
                fc2_secret_values,
                fc2_config.mask_seed ^ 0x4643324d504bULL)};
#endif
        if (two_party) {
            runtime::warmup_sci_bridge_runtime();
        }
        const ckks_matrix::GpuCkksBackend* qkv_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* mha_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* fc1_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* fc2_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* softmax_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* layernorm_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* gelu_gpu_backend_ptr = nullptr;
#if HIPPO_ENABLE_SEAL_COMPAT && defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
        ckks_matrix::NativeGpuCkksBackend qkv_gpu_backend =
            make_native_gpu_backend_from_seal(qkv_context, qkv_secret_key);
        ckks_matrix::NativeGpuCkksBackend mha_gpu_backend =
            make_native_gpu_backend_from_seal(mha_context, mha_secret_key);
        ckks_matrix::NativeGpuCkksBackend fc1_gpu_backend =
            make_native_gpu_backend_from_seal(fc1_context, fc1_secret_key);
        ckks_matrix::NativeGpuCkksBackend fc2_gpu_backend =
            make_native_gpu_backend_from_seal(fc2_context, fc2_secret_key);
        qkv_gpu_backend_ptr = &qkv_gpu_backend;
        mha_gpu_backend_ptr = &mha_gpu_backend;
        fc1_gpu_backend_ptr = &fc1_gpu_backend;
        fc2_gpu_backend_ptr = &fc2_gpu_backend;
        std::unique_ptr<ckks_matrix::NativeGpuCkksBackend>
            softmax_gpu_backend;
        std::unique_ptr<ckks_matrix::NativeGpuCkksBackend>
            layernorm_gpu_backend;
        std::unique_ptr<ckks_matrix::NativeGpuCkksBackend>
            gelu_gpu_backend;
        if (env_flag_enabled("HIPPO_NATIVE_NONLINEAR_BACKEND", true)) {
            softmax_gpu_backend =
                std::make_unique<ckks_matrix::NativeGpuCkksBackend>(
                    make_native_gpu_backend_from_seal(softmax_context,
                                                      softmax_secret_key));
            layernorm_gpu_backend =
                std::make_unique<ckks_matrix::NativeGpuCkksBackend>(
                    make_native_gpu_backend_from_seal(layernorm_context,
                                                      layernorm_secret_key));
            gelu_gpu_backend =
                std::make_unique<ckks_matrix::NativeGpuCkksBackend>(
                    make_native_gpu_backend_from_seal(gelu_context,
                                                      gelu_secret_key));
            softmax_gpu_backend_ptr = softmax_gpu_backend.get();
            layernorm_gpu_backend_ptr = layernorm_gpu_backend.get();
            gelu_gpu_backend_ptr = gelu_gpu_backend.get();
        }
#endif
        const double setup_ms = elapsed_ms(setup_start);

        const double hidden_state_std =
            std::stod(arg_value(argc, argv, "--hidden-std=", "1.0"));
        const double linear_weight_std =
            std::stod(arg_value(argc, argv, "--weight-std=", "0.02"));
        const double mpc_share_mask_std =
            std::stod(arg_value(argc, argv, "--share-mask-std=", "1.0"));
        const double hidden_amplitude =
            uniform_amplitude_for_std(hidden_state_std);
        const double weight_amplitude =
            uniform_amplitude_for_std(linear_weight_std);
        const double share_mask_amplitude =
            uniform_amplitude_for_std(mpc_share_mask_std);
        std::cout << std::fixed << std::setprecision(6)
                  << "randomization: hidden_std~" << hidden_state_std
                  << " uniform_amplitude=" << hidden_amplitude
                  << " weight_std~" << linear_weight_std
                  << " uniform_amplitude=" << weight_amplitude
                  << " share_mask_std~" << mpc_share_mask_std
                  << " uniform_amplitude=" << share_mask_amplitude
                  << " synthetic_weights=reuse_demo_encoder_layer_seeds"
                  << std::defaultfloat << '\n';

        HostMatrix reference_state =
            make_matrix(qkv_config.hidden_size, qkv_config.sequence_length,
                        0x494e505554313238ULL, hidden_amplitude);
        linear::MpcMatrixShares state_shares =
            make_matrix_shares(reference_state, 0x494e5055544d5043ULL,
                               share_mask_amplitude);
        if (two_party) {
            state_shares =
                runtime::keep_local_matrix_share(state_shares, two_party->party());
        }

        const linear::LinearQkvWeights qkv_weights{
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x51574549474854ULL, weight_amplitude),
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x4b574549474854ULL, weight_amplitude),
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x56574549474854ULL, weight_amplitude)};
        const HostMatrix mha_weight_transposed =
            make_matrix(mha_config.hidden_size, mha_config.hidden_size,
                        0x4f574549474854ULL, weight_amplitude);
        const HostMatrix fc1_weight_transposed =
            make_matrix(fc1_config.intermediate_size, fc1_config.hidden_size,
                        0x4643315745494748ULL, weight_amplitude);
        const HostMatrix fc2_weight_transposed =
            make_matrix(fc2_config.hidden_size, fc2_config.intermediate_size,
                        0x4643325745494748ULL, weight_amplitude);

        std::vector<StageSummary> aggregate_stages;
        double reference_total_ms = 0.0;
        double measured_total_ms = 0.0;

        for (std::size_t layer = 0; layer < layers; ++layer) {
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer << '\n';
                if (two_party) {
                    linear::MpcMatrixShares input_check =
                        two_party->reconstruct_matrix_shares_for_compat(
                            state_shares, "encoder24 layer input debug");
                    const HostMatrix input_open = open_shares(input_check);
                    const ErrorStats input_error =
                        compare_matrices(input_open, reference_state);
                    std::cerr << "[encoder24] layer " << layer
                              << " input open max_abs="
                              << max_abs_matrix(input_open)
                              << " mse_vs_reference="
                              << input_error.mse
                              << " max_abs_error="
                              << input_error.max_abs_error
                              << '\n';
                }
            }

            const auto reference_start = Clock::now();
            const HostMatrix q_reference =
                multiply_left_plain(qkv_weights.q_transposed, reference_state);
            const HostMatrix k_reference =
                multiply_left_plain(qkv_weights.k_transposed, reference_state);
            const HostMatrix v_reference =
                multiply_left_plain(qkv_weights.v_transposed, reference_state);
            const std::vector<HostMatrix> score_reference =
                linear::reference_scores_from_transposed_qk(
                    q_reference, k_reference, score_config);
            const std::vector<HostMatrix> softmax_reference =
                nolinear::reference_euston_softmax(
                    score_reference, softmax_config);
            const std::vector<HostMatrix> softmax_approx_reference =
                nolinear::reference_euston_softmax_approx(
                    score_reference, softmax_config);
            const HostMatrix attention_reference =
                linear::reference_attention_head_from_transposed_softmax_v(
                    softmax_reference, v_reference, attention_config);
            const HostMatrix mha_reference =
                linear::reference_multi_head_attention_from_transposed(
                    mha_weight_transposed, attention_reference, mha_config);
            const HostMatrix attn_residual_reference =
                add_matrices(reference_state, mha_reference);

            nolinear::EustonLayerNormConfig layernorm1_config = layernorm_config;
            nolinear::EustonLayerNormConfig layernorm2_config = layernorm_config;
            const LayerNormCalibrationStats layernorm1_calibration =
                layernorm_sum_sq_stats(attn_residual_reference, layernorm1_config);
            layernorm1_config.calibration_sum_sq =
                layernorm_calibration_cap > 0.0
                    ? std::min(layernorm1_calibration.avg_sum_sq,
                               layernorm_calibration_cap)
                    : layernorm1_calibration.avg_sum_sq;

            const HostMatrix layernorm1_reference =
                nolinear::reference_euston_layernorm(
                    attn_residual_reference, layernorm1_config);
            const HostMatrix fc1_reference =
                linear::reference_linear_fc1_from_transposed(
                    fc1_weight_transposed, layernorm1_reference, fc1_config);
            const HostMatrix gelu_reference =
                nolinear::reference_moai_gelu_polynomial(
                    fc1_reference, gelu_config);
            const HostMatrix fc2_reference =
                linear::reference_linear_fc2_from_transposed(
                    fc2_weight_transposed, gelu_reference, fc2_config);
            const HostMatrix ffn_residual_reference =
                add_matrices(layernorm1_reference, fc2_reference);
            const LayerNormCalibrationStats layernorm2_calibration =
                layernorm_sum_sq_stats(ffn_residual_reference, layernorm2_config);
            layernorm2_config.calibration_sum_sq =
                layernorm_calibration_cap > 0.0
                    ? std::min(layernorm2_calibration.avg_sum_sq,
                               layernorm_calibration_cap)
                    : layernorm2_calibration.avg_sum_sq;
            const HostMatrix layernorm2_reference =
                nolinear::reference_euston_layernorm(
                    ffn_residual_reference, layernorm2_config);
            reference_total_ms += elapsed_ms(reference_start);

            std::vector<StageSummary> layer_stages;
            const auto layer_start = Clock::now();

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " input max_abs p0="
                          << max_abs_matrix(state_shares.p0)
                          << " p1=" << max_abs_matrix(state_shares.p1)
                          << '\n';
                std::cerr << "[encoder24] layer " << layer << " QKV\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            linear::LinearQkvResult qkv = linear::run_linear_qkv(
                qkv_config, qkv_context, qkv_public_key, qkv_secret_key,
                qkv_modpack_keys, state_shares, qkv_weights,
                qkv_gpu_backend_ptr);
#else
            linear::LinearQkvResult qkv = linear::run_linear_qkv(
                qkv_config, qkv_context, qkv_modpack_keys,
                state_shares, qkv_weights);
#endif
            layer_stages.push_back({"QKV", qkv.total_ms, qkv_comm(qkv)});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Q max_abs p0=" << max_abs_matrix(qkv.q.p0)
                          << " p1=" << max_abs_matrix(qkv.q.p1)
                          << " K max_abs p0=" << max_abs_matrix(qkv.k.p0)
                          << " p1=" << max_abs_matrix(qkv.k.p1)
                          << " V max_abs p0=" << max_abs_matrix(qkv.v.p0)
                          << " p1=" << max_abs_matrix(qkv.v.p1)
                          << '\n';
                if (!two_party) {
                    const ErrorStats q_error =
                        compare_matrices(open_shares(qkv.q), q_reference);
                    const ErrorStats k_error =
                        compare_matrices(open_shares(qkv.k), k_reference);
                    const ErrorStats v_error =
                        compare_matrices(open_shares(qkv.v), v_reference);
                    std::cerr << "[encoder24] layer " << layer
                              << " Q/K/V mse_vs_reference="
                              << q_error.mse << '/'
                              << k_error.mse << '/'
                              << v_error.mse
                              << " max_abs_error="
                              << q_error.max_abs_error << '/'
                              << k_error.max_abs_error << '/'
                              << v_error.max_abs_error
                              << '\n';
                } else {
                    linear::MpcMatrixShares q_check =
                        two_party->reconstruct_matrix_shares_for_compat(
                            qkv.q, "encoder24 Q debug");
                    linear::MpcMatrixShares k_check =
                        two_party->reconstruct_matrix_shares_for_compat(
                            qkv.k, "encoder24 K debug");
                    linear::MpcMatrixShares v_check =
                        two_party->reconstruct_matrix_shares_for_compat(
                            qkv.v, "encoder24 V debug");
                    const ErrorStats q_error =
                        compare_matrices(open_shares(q_check), q_reference);
                    const ErrorStats k_error =
                        compare_matrices(open_shares(k_check), k_reference);
                    const ErrorStats v_error =
                        compare_matrices(open_shares(v_check), v_reference);
                    std::cerr << "[encoder24] layer " << layer
                              << " Q/K/V mse_vs_reference="
                              << q_error.mse << '/'
                              << k_error.mse << '/'
                              << v_error.mse
                              << " max_abs_error="
                              << q_error.max_abs_error << '/'
                              << k_error.max_abs_error << '/'
                              << v_error.max_abs_error
                              << '\n';
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Attention score\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            linear::LinearScoreResult score = linear::run_linear_score(
                score_config, score_context, score_public_key, score_secret_key,
                score_galois_keys, score_relin_keys, qkv.q, qkv.k);
#else
            linear::LinearScoreResult score = linear::run_linear_score(
                score_config, score_context, score_key_bundle, qkv.q, qkv.k);
#endif
            layer_stages.push_back({"Attention score", score.total_ms,
                                    linear_score_comm(score)});
            if (verbose && !two_party) {
                const ErrorStats score_error =
                    compare_score_matrices(
                        linear::open_score_shares(score.scores),
                        score_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " score mse_vs_reference="
                          << score_error.mse
                          << " max_abs_error="
                          << score_error.max_abs_error
                          << '\n';
            } else if (verbose && two_party) {
                linear::MpcScoreShares score_check =
                    two_party->reconstruct_score_shares_for_compat(
                        score.scores, "encoder24 score debug");
                const ErrorStats score_error =
                    compare_score_matrices(
                        linear::open_score_shares(score_check),
                        score_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " score mse_vs_reference="
                          << score_error.mse
                          << " max_abs_error="
                          << score_error.max_abs_error
                          << '\n';
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " softmax_euston\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            nolinear::EustonSoftmaxResult softmax =
                nolinear::run_euston_softmax_mpc(
                    softmax_config, softmax_context, softmax_public_key,
                    softmax_secret_key, softmax_galois_keys, softmax_relin_keys,
                    score.scores, softmax_gpu_backend_ptr);
#else
            nolinear::EustonSoftmaxResult softmax =
                nolinear::run_euston_softmax_mpc(
                    softmax_config, softmax_context, softmax_key_bundle,
                    score.scores);
#endif
            layer_stages.push_back({"softmax_euston", softmax.total_ms,
                                    softmax_comm(softmax)});
            if (verbose && !two_party) {
                const auto softmax_open =
                    linear::open_score_shares(softmax.probabilities_mpc);
                const ErrorStats softmax_error =
                    compare_score_matrices(softmax_open, softmax_reference);
                const ErrorStats softmax_approx_error =
                    compare_score_matrices(
                        softmax_open, softmax_approx_reference);
                double softmax_max_abs = 0.0;
                for (const auto& matrix : softmax_open) {
                    softmax_max_abs =
                        std::max(softmax_max_abs, max_abs_matrix(matrix));
                }
                std::cerr << "[encoder24] layer " << layer
                          << " softmax open max_abs="
                          << softmax_max_abs
                          << " mse_vs_exact_reference="
                          << softmax_error.mse
                          << " max_abs_error="
                          << softmax_error.max_abs_error
                          << " mse_vs_euston_approx="
                          << softmax_approx_error.mse
                          << " approx_max_abs_error="
                          << softmax_approx_error.max_abs_error
                          << '\n';
            } else if (verbose && two_party) {
                linear::MpcScoreShares softmax_check =
                    two_party->reconstruct_score_shares_for_compat(
                        softmax.probabilities_mpc,
                        "encoder24 softmax debug");
                const auto softmax_open =
                    linear::open_score_shares(softmax_check);
                const ErrorStats softmax_error =
                    compare_score_matrices(softmax_open, softmax_reference);
                const ErrorStats softmax_approx_error =
                    compare_score_matrices(
                        softmax_open, softmax_approx_reference);
                double softmax_max_abs = 0.0;
                for (const auto& matrix : softmax_open) {
                    softmax_max_abs =
                        std::max(softmax_max_abs, max_abs_matrix(matrix));
                }
                std::cerr << "[encoder24] layer " << layer
                          << " softmax open max_abs="
                          << softmax_max_abs
                          << " mse_vs_exact_reference="
                          << softmax_error.mse
                          << " max_abs_error="
                          << softmax_error.max_abs_error
                          << " mse_vs_euston_approx="
                          << softmax_approx_error.mse
                          << " approx_max_abs_error="
                          << softmax_approx_error.max_abs_error
                          << '\n';
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Attention head\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            linear::AttentionHeadResult attention = linear::run_attention_head(
                attention_config, attention_context, attention_public_key,
                attention_secret_key, attention_galois_keys, attention_relin_keys,
                softmax.probabilities_mpc, qkv.v);
#else
            linear::AttentionHeadResult attention = linear::run_attention_head(
                attention_config, attention_context, attention_key_bundle,
                softmax.probabilities_mpc, qkv.v);
#endif
            layer_stages.push_back({"Attention head", attention.total_ms,
                                    attention_head_comm(attention)});
            if (verbose && !two_party) {
                const HostMatrix attention_open =
                    open_shares(attention.output_transposed);
                const ErrorStats attention_error =
                    compare_matrices(attention_open, attention_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " attention open max_abs="
                          << max_abs_matrix(attention_open)
                          << " mse_vs_reference="
                          << attention_error.mse
                          << " max_abs_error="
                          << attention_error.max_abs_error
                          << '\n';
            } else if (verbose && two_party) {
                linear::MpcMatrixShares attention_check =
                    two_party->reconstruct_matrix_shares_for_compat(
                        attention.output_transposed,
                        "encoder24 attention debug");
                const HostMatrix attention_open = open_shares(attention_check);
                const ErrorStats attention_error =
                    compare_matrices(attention_open, attention_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " attention open max_abs="
                          << max_abs_matrix(attention_open)
                          << " mse_vs_reference="
                          << attention_error.mse
                          << " max_abs_error="
                          << attention_error.max_abs_error
                          << '\n';
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Multi-head attention\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            linear::MultiHeadAttentionResult mha = linear::run_multi_head_attention(
                mha_config, mha_context, mha_public_key, mha_secret_key,
                mha_modpack_keys, attention.output_transposed,
                mha_weight_transposed, mha_gpu_backend_ptr);
#else
            linear::MultiHeadAttentionResult mha = linear::run_multi_head_attention(
                mha_config, mha_context, mha_modpack_keys,
                attention.output_transposed, mha_weight_transposed);
#endif
            layer_stages.push_back({"Multi-head attention", mha.total_ms,
                                    multi_head_comm(mha)});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " MHA output max_abs p0="
                          << max_abs_matrix(mha.output_transposed.p0)
                          << " p1="
                          << max_abs_matrix(mha.output_transposed.p1)
                          << '\n';
                if (!two_party) {
                    const HostMatrix mha_open =
                        open_shares(mha.output_transposed);
                    const ErrorStats mha_error =
                        compare_matrices(mha_open, mha_reference);
                    std::cerr << "[encoder24] layer " << layer
                              << " MHA open max_abs="
                              << max_abs_matrix(mha_open)
                              << " mse_vs_reference="
                              << mha_error.mse
                              << " max_abs_error="
                              << mha_error.max_abs_error
                              << '\n';
                } else {
                    linear::MpcMatrixShares mha_check =
                        two_party->reconstruct_matrix_shares_for_compat(
                            mha.output_transposed,
                            "encoder24 MHA debug");
                    const HostMatrix mha_open = open_shares(mha_check);
                    const ErrorStats mha_error =
                        compare_matrices(mha_open, mha_reference);
                    std::cerr << "[encoder24] layer " << layer
                              << " MHA open max_abs="
                              << max_abs_matrix(mha_open)
                              << " mse_vs_reference="
                              << mha_error.mse
                              << " max_abs_error="
                              << mha_error.max_abs_error
                              << '\n';
                }
            }

            if (two_party) {
                double refresh_ms = 0.0;
                std::uint64_t refresh_comm = 0;
                mha.output_transposed = refresh_wrapped_matrix_two_party(
                    two_party.get(), mha.output_transposed,
                    0x4d48415245465200ULL + layer,
                    share_mask_amplitude, std::ldexp(1.0, 20), 1024.0,
                    refresh_ms, refresh_comm);
                layer_stages.push_back({"MHA two-party share refresh",
                                        refresh_ms, refresh_comm});
                if (verbose) {
                    std::cerr << "[encoder24] layer " << layer
                              << " MHA share refresh ms=" << refresh_ms
                              << " comm_MB=" << bytes_to_mb(refresh_comm)
                              << '\n';
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Residual add after attention\n";
            }
            const auto attn_residual_start = Clock::now();
            linear::MpcMatrixShares attn_residual =
                add_shares(state_shares, mha.output_transposed);
            layer_stages.push_back({"Residual add after attention",
                                    elapsed_ms(attn_residual_start), 0});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " attention residual max_abs p0="
                          << max_abs_matrix(attn_residual.p0)
                          << " p1=" << max_abs_matrix(attn_residual.p1)
                          << '\n';
                if (!two_party) {
                    const HostMatrix residual_open =
                        open_shares(attn_residual);
                    const ErrorStats residual_error =
                        compare_matrices(residual_open,
                                         attn_residual_reference);
                    std::cerr << "[encoder24] layer " << layer
                              << " attention residual open max_abs="
                              << max_abs_matrix(residual_open)
                              << " mse_vs_reference="
                              << residual_error.mse
                              << " max_abs_error="
                              << residual_error.max_abs_error
                              << '\n';
                } else {
                    linear::MpcMatrixShares residual_check =
                        two_party->reconstruct_matrix_shares_for_compat(
                            attn_residual,
                            "encoder24 attention residual debug");
                    const HostMatrix residual_open = open_shares(residual_check);
                    const ErrorStats residual_error =
                        compare_matrices(residual_open,
                                         attn_residual_reference);
                    std::cerr << "[encoder24] layer " << layer
                              << " attention residual open max_abs="
                              << max_abs_matrix(residual_open)
                              << " mse_vs_reference="
                              << residual_error.mse
                              << " max_abs_error="
                              << residual_error.max_abs_error
                              << '\n';
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm 1\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            nolinear::EustonLayerNormResult layernorm1 =
                nolinear::run_euston_layernorm(
                    layernorm1_config, layernorm_context, layernorm_public_key,
                    layernorm_secret_key, layernorm_galois_keys,
                    layernorm_relin_keys, attn_residual,
                    layernorm_gpu_backend_ptr);
#else
            nolinear::EustonLayerNormResult layernorm1 =
                nolinear::run_euston_layernorm(
                    layernorm1_config, layernorm_context,
                    layernorm_key_bundle, attn_residual);
#endif
            layer_stages.push_back({"LayerNorm 1", layernorm1.total_ms,
                                    layernorm_comm(layernorm1)});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm1 output max_abs p0="
                          << max_abs_matrix(layernorm1.normalized_mpc.p0)
                          << " p1="
                          << max_abs_matrix(layernorm1.normalized_mpc.p1)
                          << '\n';
                if (!two_party) {
                    const HostMatrix layernorm1_open =
                        open_shares(layernorm1.normalized_mpc);
                    const ErrorStats layernorm1_error =
                        compare_matrices(layernorm1_open,
                                         layernorm1_reference);
                    std::cerr << "[encoder24] layer " << layer
                              << " LayerNorm1 open max_abs="
                              << max_abs_matrix(layernorm1_open)
                              << " mse_vs_reference="
                              << layernorm1_error.mse
                              << " max_abs_error="
                              << layernorm1_error.max_abs_error
                              << '\n';
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer << " FC1\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            linear::LinearFc1Result fc1 = linear::run_linear_fc1(
                fc1_config, fc1_context, fc1_public_key, fc1_secret_key,
                fc1_modpack_keys, layernorm1.normalized_mpc,
                fc1_weight_transposed, fc1_gpu_backend_ptr);
#else
            linear::LinearFc1Result fc1 = linear::run_linear_fc1(
                fc1_config, fc1_context, fc1_modpack_keys,
                layernorm1.normalized_mpc, fc1_weight_transposed);
#endif
            layer_stages.push_back({"FC1", fc1.total_ms, fc1_comm(fc1)});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " FC1 output max_abs p0="
                          << max_abs_matrix(fc1.output_transposed.p0)
                          << " p1="
                          << max_abs_matrix(fc1.output_transposed.p1)
                          << '\n';
                if (!two_party) {
                    const ErrorStats fc1_error =
                        compare_matrices(
                            open_shares(fc1.output_transposed),
                            fc1_reference);
                    std::cerr << "[encoder24] layer " << layer
                              << " FC1 mse_vs_reference="
                              << fc1_error.mse
                              << " max_abs_error="
                              << fc1_error.max_abs_error
                              << '\n';
                }
            }

            if (two_party) {
                double refresh_ms = 0.0;
                std::uint64_t refresh_comm = 0;
                fc1.output_transposed = refresh_wrapped_matrix_two_party(
                    two_party.get(), fc1.output_transposed,
                    0x4643315245465200ULL + layer,
                    share_mask_amplitude, std::ldexp(1.0, 20), 10.0,
                    refresh_ms, refresh_comm);
                layer_stages.push_back({"FC1 two-party share refresh",
                                        refresh_ms, refresh_comm});
                if (verbose) {
                    const HostMatrix fc1_refresh_open =
                        open_shares(fc1.output_transposed);
                    std::cerr << "[encoder24] layer " << layer
                              << " FC1 share refresh ms=" << refresh_ms
                              << " comm_MB=" << bytes_to_mb(refresh_comm)
                              << " p0="
                              << max_abs_matrix(fc1.output_transposed.p0)
                              << " p1="
                              << max_abs_matrix(fc1.output_transposed.p1)
                              << " open="
                              << max_abs_matrix(fc1_refresh_open)
                              << '\n';
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer << " GELU\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            nolinear::MoaiGeluResult gelu = nolinear::run_moai_gelu(
                gelu_config, gelu_context, gelu_public_key, gelu_secret_key,
                gelu_galois_keys, gelu_relin_keys, fc1.output_transposed,
                gelu_gpu_backend_ptr);
#else
            nolinear::MoaiGeluResult gelu = nolinear::run_moai_gelu(
                gelu_config, gelu_context, gelu_key_bundle,
                fc1.output_transposed);
#endif
            layer_stages.push_back({"GELU", gelu.total_ms, gelu_comm(gelu)});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " GELU output max_abs p0="
                          << max_abs_matrix(gelu.gelu_mpc.p0)
                          << " p1=" << max_abs_matrix(gelu.gelu_mpc.p1)
                          << '\n';
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer << " FC2\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            linear::LinearFc2Result fc2 = linear::run_linear_fc2(
                fc2_config, fc2_context, fc2_public_key, fc2_secret_key,
                fc2_modpack_keys, gelu.gelu_mpc, fc2_weight_transposed,
                fc2_gpu_backend_ptr);
#else
            linear::LinearFc2Result fc2 = linear::run_linear_fc2(
                fc2_config, fc2_context, fc2_modpack_keys,
                gelu.gelu_mpc, fc2_weight_transposed);
#endif
            layer_stages.push_back({"FC2", fc2.total_ms, fc2_comm(fc2)});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " FC2 output max_abs p0="
                          << max_abs_matrix(fc2.output_transposed.p0)
                          << " p1="
                          << max_abs_matrix(fc2.output_transposed.p1)
                          << '\n';
            }

            if (two_party) {
                double refresh_ms = 0.0;
                std::uint64_t refresh_comm = 0;
                fc2.output_transposed = refresh_wrapped_matrix_two_party(
                    two_party.get(), fc2.output_transposed,
                    0x4643325245465200ULL + layer,
                    share_mask_amplitude, std::ldexp(1.0, 20), 1024.0,
                    refresh_ms, refresh_comm);
                layer_stages.push_back({"FC2 two-party share refresh",
                                        refresh_ms, refresh_comm});
                if (verbose) {
                    std::cerr << "[encoder24] layer " << layer
                              << " FC2 share refresh ms=" << refresh_ms
                              << " comm_MB=" << bytes_to_mb(refresh_comm)
                              << '\n';
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Residual add after FFN\n";
            }
            const auto ffn_residual_start = Clock::now();
            linear::MpcMatrixShares ffn_residual =
                add_shares(layernorm1.normalized_mpc, fc2.output_transposed);
            layer_stages.push_back({"Residual add after FFN",
                                    elapsed_ms(ffn_residual_start), 0});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " FFN residual max_abs p0="
                          << max_abs_matrix(ffn_residual.p0)
                          << " p1=" << max_abs_matrix(ffn_residual.p1)
                          << '\n';
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm 2\n";
            }
#if HIPPO_ENABLE_SEAL_COMPAT
            nolinear::EustonLayerNormResult layernorm2 =
                nolinear::run_euston_layernorm(
                    layernorm2_config, layernorm_context, layernorm_public_key,
                    layernorm_secret_key, layernorm_galois_keys,
                    layernorm_relin_keys, ffn_residual,
                    layernorm_gpu_backend_ptr);
#else
            nolinear::EustonLayerNormResult layernorm2 =
                nolinear::run_euston_layernorm(
                    layernorm2_config, layernorm_context,
                    layernorm_key_bundle, ffn_residual);
#endif
            layer_stages.push_back({"LayerNorm 2", layernorm2.total_ms,
                                    layernorm_comm(layernorm2)});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm2 output max_abs p0="
                          << max_abs_matrix(layernorm2.normalized_mpc.p0)
                          << " p1="
                          << max_abs_matrix(layernorm2.normalized_mpc.p1)
                          << '\n';
            }

            for (const auto& stage : layer_stages) {
                add_aggregate_stage(aggregate_stages, stage.name,
                                    stage.ms, stage.comm_bytes);
            }
            const double layer_ms = elapsed_ms(layer_start);
            measured_total_ms += layer_ms;
            const std::uint64_t layer_comm = sum_stage_comm(layer_stages);
            std::cout << "encoder_layer[" << layer << "]"
                      << " measured_ms=" << std::fixed << std::setprecision(3)
                      << layer_ms
                      << " stage_sum_ms=" << sum_stage_ms(layer_stages)
                      << " comm_MB=" << bytes_to_mb(layer_comm)
                      << " ln1_calib=" << std::scientific << std::setprecision(6)
                      << layernorm1_config.calibration_sum_sq
                      << " ln2_calib=" << layernorm2_config.calibration_sum_sq
                      << std::defaultfloat << '\n';

            state_shares = std::move(layernorm2.normalized_mpc);
            reference_state = std::move(layernorm2_reference);
        }

        const double aggregate_stage_ms = sum_stage_ms(aggregate_stages);
        const std::uint64_t aggregate_comm = sum_stage_comm(aggregate_stages);

        linear::MpcMatrixShares final_check = state_shares;
        if (two_party) {
            final_check = two_party->reconstruct_matrix_shares_for_compat(
                state_shares, "encoder 24-layer final validation");
        }
        const HostMatrix final_open = open_shares(final_check);
        const ErrorStats final_error =
            compare_matrices(final_open, reference_state);

        long double checksum = 0.0L;
        for (const auto& row : final_open) {
            for (double value : row) {
                checksum += value;
            }
        }

        std::cout << "setup_ms=" << std::fixed << std::setprecision(3)
                  << setup_ms << '\n';
        std::cout << layers << "-layer aggregate stage breakdown:\n";
        for (const auto& stage : aggregate_stages) {
            print_stage(stage);
        }
        std::cout << std::left << std::setw(34) << "total(stage sum)"
                  << " time_ms=" << std::right << std::setw(12)
                  << std::fixed << std::setprecision(3) << aggregate_stage_ms
                  << " comm_MB=" << std::setw(10)
                  << bytes_to_mb(aggregate_comm) << '\n';
        std::cout << std::left << std::setw(34) << "total(measured)"
                  << " time_ms=" << std::right << std::setw(12)
                  << measured_total_ms
                  << " comm_MB=" << std::setw(10)
                  << bytes_to_mb(aggregate_comm) << '\n';
        std::cout << "reference_plain_ms=" << std::fixed << std::setprecision(3)
                  << reference_total_ms << '\n';
        std::cout << std::scientific << std::setprecision(6)
                  << "final_open_checksum_for_demo="
                  << static_cast<double>(checksum) << '\n'
                  << "encoder_24layer_total_MSE_vs_plain_reference="
                  << final_error.mse
                  << " max_abs_error=" << final_error.max_abs_error
                  << " worst=(" << final_error.worst_row << ','
                  << final_error.worst_col << ")"
                  << " actual=" << final_error.worst_actual
                  << " expected=" << final_error.worst_expected << '\n';
        if (two_party) {
            two_party->sync();
            const runtime::SciBridgeStats sci_stats =
                runtime::sci_bridge_stats();
            const std::uint64_t main_runtime_rounds = two_party->rounds();
            std::cout << std::fixed << std::setprecision(3)
                      << "two_party_socket_comm_MB="
                      << bytes_to_mb(two_party->comm_bytes())
                      << " rounds=" << main_runtime_rounds
                      << " main_runtime_rounds=" << main_runtime_rounds
                      << " sci_f2r_rounds=" << sci_stats.f2r_rounds
                      << " sci_f2r_calls=" << sci_stats.f2r_calls
                      << " sci_f2r_comm_MB="
                      << bytes_to_mb(sci_stats.f2r_comm_bytes)
                      << " sci_bridge_setup_rounds="
                      << sci_stats.setup_rounds
                      << " sci_bridge_setup_comm_MB="
                      << bytes_to_mb(sci_stats.setup_comm_bytes)
                      << " sci_bridge_setup_ms="
                      << sci_stats.setup_ms
                      << std::defaultfloat << '\n';
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "demo_encoder_24layer failed: " << ex.what() << '\n';
        return 1;
    }
}
