//! Verified irreducible polynomial roots, consistent Cantor bases, and embedding tables.
//!
//! Defining irreducible polynomials over GF(4) = GF(2)[ω] / (ω² + ω + 1):
//! - `F4Poly16`:  W^8  + W^3  + W   + ω
//! - `F4Poly32`:  Z^16 + Z^3  + Z   + ω
//! - `F4Poly64`:  Y^32 + Y^3  + Y   + ω
//! - `F4Poly128`: X^64 + X^21 + X^2 + ω
//!
//! All subfield embeddings form a transitive chain `F4Poly16 ↪ F4Poly32 ↪ F4Poly64 ↪ F4Poly128`
//! that fixes `1` and `ω` and maps each Cantor basis vector `v_i` to `v_i`.

use std::sync::LazyLock;

use super::{BinaryField, F4Poly32, F4Poly64, F4Poly128};

pub(crate) const ROOT_16_TO_32: u32 = 0x1199_fe11;
pub(crate) const ROOT_32_TO_64: u64 = 0xe264_6910_54db_0a12;
pub(crate) const ROOT_64_TO_128: u128 = 0x7988_f2b6_fe08_4dba_fdf4_4095_77d4_a71e;
pub(crate) const ROOT_16_TO_64: u64 = 0xe442_735b_b261_9397;
pub(crate) const ROOT_32_TO_128: u128 = 0x882e_3383_2b27_a5cb_b3ba_90d3_04be_455e;
pub(crate) const ROOT_16_TO_128: u128 = 0x79f0_3554_d679_72bc_158c_0557_17b1_b896;

pub(crate) const CANTOR_BASIS_16: [u16; 16] = [
    0x0001, 0x0100, 0x1dbc, 0xa01c, 0xec02, 0x534c, 0x04be, 0x044a, 0xb74a, 0x5d5e, 0x0c14, 0xbde8,
    0x4c16, 0xa2e4, 0x5d22, 0x3b1e,
];

pub(crate) const CANTOR_BASIS_32: [u32; 32] = [
    0x0000_0001,
    0x0001_0000,
    0xaaee_e3d8,
    0x4937_aaef,
    0x16ab_5d4d,
    0xa83f_5f9c,
    0x57ad_59d0,
    0xb0e8_557c,
    0xeef4_1483,
    0x5405_48b6,
    0x1c36_b3f5,
    0x17e2_fc47,
    0x0299_e4da,
    0x02e2_eff5,
    0xb0e5_a0e3,
    0xf2dd_5fde,
    0x42b6_fff0,
    0xb450_bc76,
    0xeba7_5ece,
    0x4cc4_fd90,
    0x12a8_42c4,
    0x077b_06da,
    0xad51_5724,
    0xe109_a30a,
    0xf686_f3b6,
    0x464e_06f2,
    0xb01c_f668,
    0x588c_0838,
    0xa197_4490,
    0x5da9_4fe8,
    0x1284_3752,
    0x3424_0446,
];

pub(crate) const CANTOR_BASIS_64: [u64; 64] = [
    0x0000_0000_0000_0001,
    0x0000_0001_0000_0000,
    0x0045_a0e9_abe1_b9f5,
    0xaba4_191d_0045_a0e8,
    0x5414_17fa_e3d1_d516,
    0x1c24_7b18_ffb0_0ee7,
    0xb9bd_8f20_bac2_8ab3,
    0x4b4f_6970_a5dc_54d1,
    0xa6c5_0dcc_bd6c_ef58,
    0x42ff_1dd9_b99e_7347,
    0xb41b_502c_ba95_f518,
    0xf6d5_6ed1_e4b8_7b21,
    0xf425_523a_5e55_ed77,
    0x5c41_e626_ec40_fd2c,
    0x0ba1_1a2f_e2ce_332b,
    0x0dc9_6de4_451d_5d8e,
    0xa46c_f2c6_e1b0_75a9,
    0x448a_2139_abe6_ebd8,
    0x1ced_3e55_f52f_cbb4,
    0x173b_4ab3_5459_438c,
    0xac1f_02f5_5079_8e52,
    0x4bbe_f7bc_4645_dae5,
    0xa38a_6513_e356_f382,
    0x42e1_2c5f_b5c5_8b76,
    0xb0a7_d0cd_1a2f_58b4,
    0x40a0_3d9a_fe25_dd0b,
    0x1dcc_0fe9_f5a4_03ca,
    0xbdb0_bcbe_b2e7_b85a,
    0xfd99_7167_f0dc_09a2,
    0xe43c_0552_56b3_caf6,
    0xea87_8197_a4ba_aa9a,
    0x50c0_f0c0_bb1f_d3dc,
    0x1ce7_fd47_5e74_58ba,
    0x0fa2_542e_0f37_8240,
    0xbef9_11f1_4c48_304c,
    0x51a4_f850_47c1_b8f2,
    0x0445_4cf9_b598_85cc,
    0xae1d_0597_090b_ce12,
    0xe693_9ea5_1cf7_06b0,
    0xe958_2664_1f2b_d1c4,
    0x5274_a5c6_f7d6_78ac,
    0x1a8e_728c_fe74_7804,
    0xa642_c7a6_add0_b37a,
    0x4364_0f40_bdca_0872,
    0xac00_0f52_b550_a764,
    0xe14f_ec11_578e_837c,
    0x4111_e70d_e91b_c190,
    0x1999_2b85_eb25_34e4,
    0x0a20_06d4_53e9_463a,
    0xbe7c_83b6_ed88_548c,
    0x4d02_d6de_0826_292c,
    0xa4b4_613c_f742_3fe2,
    0x4410_2f2e_ad8a_a35e,
    0x05ad_c155_56f8_18a4,
    0x00af_2e53_1ee1_abac,
    0xaeb0_c810_efbf_b8fc,
    0x493f_b943_0a9e_41a2,
    0x16a1_404b_b69b_350e,
    0x1efb_40ad_4ca7_986e,
    0x1511_1bf7_032b_bcc6,
    0x04b2_f9dc_a85d_e394,
    0x1833_8bbd_ea74_1252,
    0xb9ff_8abd_90ab_fce4,
    0xd623_f2cb_4c03_c4a6,
];

pub(crate) const CANTOR_BASIS_128: [u128; 128] = [
    0x0000_0000_0000_0000_0000_0000_0000_0001,
    0x0000_0000_0000_0001_0000_0000_0000_0000,
    0x4582_4135_e732_76ad_dca9_f024_7136_a3a8,
    0x992b_b111_9604_d504_4582_4135_e732_76ac,
    0x162c_6004_840d_77e8_9b80_36eb_6996_28dc,
    0x5105_a6cb_9cad_fc9d_8f07_d115_1209_a2ec,
    0x60d2_6379_71dc_620b_efc0_019e_84fa_4926,
    0xc83b_a428_ed86_a059_7455_8487_0a43_e83b,
    0xaa97_96f6_0a1a_a85a_dd6e_63b4_5ac5_ee0f,
    0x463b_8302_5a81_5103_7480_52da_6391_7fea,
    0xa7b2_83f8_f786_878d_29fb_439d_b1ed_824e,
    0x7662_326f_6d6f_76ab_5df2_93a7_aded_172c,
    0xf8ee_a50e_32ee_53b1_e155_f09a_9ae2_1e87,
    0x8f57_913e_cd6a_bea4_26b0_866d_aa09_7098,
    0xbb10_714d_c752_65ba_dae8_e3f5_530b_d995,
    0xf886_5129_4a29_4bab_2d30_c4de_e5e9_e928,
    0x0af5_415e_65f0_97f0_bd54_70a0_4a3f_7b16,
    0xf47e_f6d5_53d8_366e_5a4a_33d0_4d46_b710,
    0xb287_9367_952c_9b76_5d81_438e_c075_7c58,
    0x7ded_c2ae_1ba1_5a82_58ac_4440_1ff1_cfae,
    0x32cd_35d5_2c9c_6095_f9fd_2479_95ad_18e0,
    0x5612_e1ac_f6db_19e0_f519_d166_cc3c_2cb4,
    0x1f08_d718_9f9f_414a_35eb_95ba_59fa_3169,
    0xec35_83b1_3ae0_8f6d_3577_37ae_624d_1be1,
    0x7ee6_759c_54e5_a75b_e4c5_3764_ca5e_122f,
    0x421b_a0c3_1417_5ff0_ffd7_d2b6_793f_fa57,
    0x95e7_91ba_bc81_4f6c_6901_d25c_bebd_7104,
    0x7776_31c5_ebe3_90f5_800e_e38b_e125_192e,
    0xedae_a0db_8318_de40_140e_a253_fd75_27e3,
    0xf943_91b3_36fe_f47d_af3e_851f_3777_048d,
    0xb3ce_80e8_fae8_5804_1e3e_87fb_42d9_9c8b,
    0x8790_c70c_b1b7_67f4_d03c_8693_396d_0592,
    0xbed8_83f2_0020_0aad_2528_82f6_7f20_58a0,
    0x133b_74fd_ef1f_6925_f098_574e_cf8a_6af0,
    0x9bea_10f7_49a9_2b72_73ce_5411_1c09_635b,
    0xe55f_00bf_e60c_2b41_cbe6_b139_1e95_9e0c,
    0xff8e_062b_2eae_efe8_9c8b_931c_ec24_6664,
    0x712f_0397_1d0e_04ef_de68_7353_bb31_f988,
    0x9dba_05ba_f5c9_2027_698d_1079_fb93_0ee1,
    0x24f8_463e_5b49_308b_4a2f_04b5_b278_b2c2,
    0x12d5_b42a_c2d4_f4ee_84bb_9310_5abc_4c54,
    0x69dc_97d1_a3e6_1425_a14f_970f_6522_e44f,
    0x11d8_35b8_5baf_7c1d_ba14_e6e8_4020_a799,
    0x4246_e0f6_b979_a3b1_eb06_a4ae_7d20_9396,
    0x4200_619a_85a1_b84c_0bb3_5727_d31f_a3e3,
    0x0104_11e4_17e8_ee3d_872e_a419_3d7f_fcd6,
    0xb1b3_4672_b377_0863_97f1_932a_0130_47f2,
    0x3e2e_b38f_e8d9_6691_a37c_1322_8f41_11aa,
    0x40df_233a_4540_eec4_29b1_85bf_dc28_7179,
    0xdca9_52b3_a0ff_a413_7767_26f8_c5c4_3c89,
    0x2d32_f260_25f4_410f_aa99_3478_f9c1_ac19,
    0x7ec7_2434_d3a4_1f1d_f1cb_6390_6f92_3912,
    0x5f52_16fe_2925_b5de_80c2_b12a_1889_e945,
    0xa1bf_b34c_236f_a99a_8b30_f76b_cb62_1b5d,
    0x9795_d2c7_258d_bebb_6a25_c346_de04_8514,
    0x0223_7332_9053_7d2e_e20a_a5dc_519b_9491,
    0xdb68_e38f_8ae0_4d91_e56d_a7cb_1682_5322,
    0xe51d_236c_04f3_d067_a15c_13c2_cc05_d95a,
    0x9110_a384_07fd_066d_c6c6_7386_8dc0_6696,
    0x9b8e_d5ee_9d74_6a85_ac92_f0f2_e6da_81ef,
    0x7bf1_c678_707b_d567_08c1_92ef_c063_ffd5,
    0xd23a_c55e_0fbb_b3ec_b2c6_81f2_5f22_9e78,
    0x27f2_8048_16a0_2c7a_a1f7_819d_6843_1692,
    0xaf6a_800d_5dd6_0152_071d_777a_8aad_ed6c,
    0xfa01_c7e6_cb07_b5cf_c6a2_1767_dfc1_b9c8,
    0x8f10_3345_8d70_4dc2_66a0_6489_d1c7_c3d8,
    0xa0de_e2cf_d68b_96d4_adf2_969f_f0ca_2f12,
    0xcd5a_25f5_21b3_a660_09aa_b1ce_492d_6858,
    0xc508_5714_06a3_ffe7_8062_c51f_519b_62e0,
    0x7a7d_0572_f73b_e2fe_7c04_746f_6be8_803a,
    0x238b_478b_bfd8_62c9_2647_14d8_5e4c_497e,
    0x7e88_4379_47e1_d453_4bd2_47c5_e40c_7e2e,
    0x813f_43c2_126e_5663_e705_02e0_709a_315a,
    0x75f2_b365_c14f_dbf9_c167_d406_f56b_0b10,
    0x35c1_6425_4224_dc13_ac58_b560_f35f_0c8a,
    0x8473_57ca_0fa2_a1ff_530f_3493_da2e_c510,
    0x5624_45b7_bc41_0009_df4c_1278_d18d_d34c,
    0x7a9b_f19f_87ec_8451_55b4_6443_afc8_5550,
    0xd17f_21f0_23fd_2863_9bd2_66a4_cdda_5312,
    0xf797_a198_5eaa_dfeb_9993_9328_7cca_8ffa,
    0xde98_d1f3_af12_35a0_01f1_92cd_8758_5efe,
    0xc5cc_31c8_f71e_fc99_221b_e59e_e59c_1768,
    0xcecc_1609_ae36_1658_238e_32c1_ad9c_612a,
    0x3b33_f294_8c21_f6f2_05e6_745a_e21b_62e2,
    0x4fd3_24da_b4f2_d9e2_c3b7_2563_4e2d_5000,
    0x345e_a65d_8ed0_e7cd_3568_6314_574c_b282,
    0x45d2_9529_57fc_b1f5_0e0f_f143_ded2_8240,
    0x9423_310c_18e2_a389_ed95_f7dc_eb84_51f0,
    0x93c7_1691_3cc7_f156_216c_87b9_678a_b73e,
    0xfe98_f4db_5069_3afc_12cf_a1d8_276b_65ee,
    0xee02_d72f_ce84_7630_5682_73c6_fa56_0f4e,
    0x9b50_72e5_5df8_a74a_9773_745f_43da_0ae8,
    0x1269_a262_d967_fd00_e875_d60d_cd25_d87a,
    0x9660_9545_8f5e_6686_82fe_615d_b17d_678c,
    0x1e68_86cf_c0f4_678d_fc76_1203_fa63_1e0a,
    0xe2ba_74d1_e0c4_6c8a_c96a_d138_234f_f93e,
    0x63a0_e610_c1cb_5bb4_12cf_f4e2_9387_f85a,
    0xf9ac_9298_b9c5_e643_0863_310e_e152_c49e,
    0x9a57_c25b_c473_db2a_6d06_e1e7_0b51_37d0,
    0x2a31_73e1_4157_93cd_5f64_0684_c97b_229c,
    0x1fd3_55de_3ac4_9716_7d46_1187_e040_0f46,
    0x6e52_064d_70ec_0733_7d90_43ea_37f3_073c,
    0x9d75_43f2_c038_6389_2976_02cb_dfcc_a50e,
    0x03ae_f59a_ece4_22b2_86d1_9712_d6d9_ad3e,
    0x1c8d_61a3_2906_5ef5_617a_b558_7f63_3ada,
    0x100a_50bb_81fe_9a69_82bc_37b8_2e82_8daa,
    0x7050_f0a7_5201_f5ed_3ea8_c311_d949_4384,
    0xcfbf_d712_3397_e8a3_d7c6_20fe_5643_e874,
    0xae13_83bb_db25_e598_15f6_a6d9_86c8_951c,
    0x302d_c34d_811b_6373_87c8_23c1_98df_feb4,
    0x9abe_73b5_273f_e7a2_171c_72e7_e806_ebcc,
    0x24bc_54bd_8d04_7cd5_a448_40f1_f606_78a8,
    0xe7a4_b0e3_5cab_6596_0750_270b_6e46_aa6c,
    0xd057_6671_a891_46e4_75c1_6618_f66b_d39a,
    0xb3d6_1398_85d1_24f5_7392_4342_9bab_262c,
    0x9456_04c7_d76e_f644_cfaf_b00c_931a_e692,
    0x3131_4651_b743_bc49_eea1_9369_2b53_e952,
    0x2e0d_b3bc_1840_32c0_32a5_a499_ed62_9ae2,
    0x009e_630d_4366_a419_679f_a06e_79d8_c52a,
    0x6216_a3a5_9042_c503_d4e3_10dc_c1ed_9f92,
    0x2f8a_9266_02de_334e_eb97_a168_db20_0c6a,
    0x30cc_73c9_1bbc_a77b_00b1_008e_d996_3c78,
    0x2e0e_520d_51dc_4b11_65df_a7a3_524b_9550,
    0x1c54_f291_25aa_c739_5106_443b_cec6_93de,
    0x0c82_6320_b4e5_3bf0_e3b5_3658_23dd_a746,
    0x57cc_e421_64d8_d03f_117a_27e6_7527_8f9c,
    0x1642_d6fe_9b59_9d4a_2591_0909_8391_6ae6,
    0xbe79_ccf4_3d4c_350d_44e8_43ec_eb82_3200,
];

/// Precomputed byte lookup tables and GFNI 8×8 affine matrices for a linear embedding
/// from `IN_BYTES`-byte `F4Poly` into `OUT_BYTES`-byte `F4Poly`.
pub(crate) struct EmbedPlan<T: Copy, const IN_BYTES: usize, const OUT_BYTES: usize> {
    /// `bytes[in_byte][val]` gives the target element contribution of input byte `in_byte`.
    pub(crate) bytes: [[T; 256]; IN_BYTES],
    /// `gfni[out_byte][in_byte]` is the 8×8 bit matrix for `vgf2p8affineqb` mapping
    /// input byte `in_byte` to output byte `out_byte`.
    #[allow(dead_code)]
    pub(crate) gfni: [[u64; IN_BYTES]; OUT_BYTES],
}

fn build_plan<T: BinaryField, const IN_BYTES: usize, const OUT_BYTES: usize>(
    root: T,
) -> EmbedPlan<T, IN_BYTES, OUT_BYTES> {
    let sub_n = IN_BYTES * 4; // degree over GF(4)
    let mut columns = vec![T::ZERO; IN_BYTES * 8];
    let mut power = T::ONE;
    for slot in &mut columns[..sub_n] {
        *slot = power;
        power *= root;
    }
    let mut power_w = T::OMEGA;
    for slot in &mut columns[sub_n..] {
        *slot = power_w;
        power_w *= root;
    }

    let bytes = std::array::from_fn(|byte_idx| {
        let mut table = [T::ZERO; 256];
        for pattern in 1usize..256 {
            let bit = pattern.trailing_zeros() as usize;
            table[pattern] = table[pattern & (pattern - 1)] + columns[8 * byte_idx + bit];
        }
        table
    });

    let gfni = std::array::from_fn(|out_byte| {
        std::array::from_fn(|in_byte| {
            let mut block = 0u64;
            for out_bit in 0..8 {
                let mut row = 0u64;
                for in_bit in 0..8 {
                    let col = columns[8 * in_byte + in_bit].to_u128_le();
                    let bit = ((col >> (8 * out_byte + out_bit)) & 1) as u64;
                    row |= bit << in_bit;
                }
                // `vgf2p8affineqb` reads output bit `out_bit`'s row from byte `7 - out_bit`.
                block |= row << (8 * (7 - out_bit));
            }
            block
        })
    });

    EmbedPlan { bytes, gfni }
}

pub(crate) static EMBED_16_TO_32: LazyLock<EmbedPlan<F4Poly32, 2, 4>> =
    LazyLock::new(|| build_plan(F4Poly32(ROOT_16_TO_32)));
pub(crate) static EMBED_16_TO_64: LazyLock<EmbedPlan<F4Poly64, 2, 8>> =
    LazyLock::new(|| build_plan(F4Poly64(ROOT_16_TO_64)));
pub(crate) static EMBED_16_TO_128: LazyLock<EmbedPlan<F4Poly128, 2, 16>> =
    LazyLock::new(|| build_plan(F4Poly128(ROOT_16_TO_128)));
pub(crate) static EMBED_32_TO_64: LazyLock<EmbedPlan<F4Poly64, 4, 8>> =
    LazyLock::new(|| build_plan(F4Poly64(ROOT_32_TO_64)));
pub(crate) static EMBED_32_TO_128: LazyLock<EmbedPlan<F4Poly128, 4, 16>> =
    LazyLock::new(|| build_plan(F4Poly128(ROOT_32_TO_128)));
pub(crate) static EMBED_64_TO_128: LazyLock<EmbedPlan<F4Poly128, 8, 16>> =
    LazyLock::new(|| build_plan(F4Poly128(ROOT_64_TO_128)));
