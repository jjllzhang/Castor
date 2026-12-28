//! Section 7.1 Concrete Security & Parameter Audit Exporter.
//!
//! Exports complete per-scale concrete security parameters, RBR bounds, setup failure probability
//! bounds, OOD collision bounds, list-size assumptions, and query counts across all 6 binary-field
//! dense multilinear PCS backends (`Binius`, `Blaze`, `Ligerito`, `FRI-Binius`, `Castor ρ=1/2`,
//! `Castor ρ=1/4`) under unified `lambda = 100`-bit pure RBR, `0`-bit PoW, for both `BLAKE3` and
//! `SHA-256` and both Castor inner schedules (`balanced`, `fast`).

use castor::InnerSchedulePreset;
use castor_bench::common::{HashChoice, parse_usize_list};
use castor_bench::pcs::{PcsBackendConfig, PcsScheme, PcsSecurityAudit, audit_pcs};
use clap::Parser;
use serde::Serialize;

#[derive(Parser, Debug)]
#[command(
    name = "dump_security_audit",
    about = "Export §7.1 per-scale concrete security & parameter audit (JSON + Markdown)"
)]
struct Args {
    /// Comma-separated log2(N) polynomial sizes (default: 17..=30 covering Table 4 & Figure 2).
    #[arg(long, default_value = "17,18,19,20,21,22,23,24,25,26,27,28,29,30")]
    n_logs: String,

    /// Comma-separated hashes (blake3,sha256).
    #[arg(long, default_value = "blake3,sha256")]
    hashes: String,

    /// Comma-separated Castor inner schedule presets (balanced,fast).
    #[arg(long, default_value = "balanced,fast")]
    schedules: String,

    /// Target pure-RBR security bits (0-bit PoW).
    #[arg(long, default_value_t = 100)]
    security_bits: usize,

    /// Castor log2(rows) (`h = 2^r`, default 5 => h=32).
    #[arg(long, default_value_t = 5)]
    castor_log_rows: usize,

    /// Optional JSON output file path.
    #[arg(long)]
    json_out: Option<String>,

    /// Optional Markdown output file path.
    #[arg(long)]
    md_out: Option<String>,
}

#[derive(Debug, Serialize)]
struct AuditEntry {
    schedule: String,
    #[serde(flatten)]
    audit: PcsSecurityAudit,
}

fn parse_hashes(s: &str) -> Vec<HashChoice> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| match x.trim().to_ascii_lowercase().as_str() {
            "blake3" => HashChoice::Blake3,
            "sha256" => HashChoice::Sha256,
            other => panic!("unknown hash '{other}'"),
        })
        .collect()
}

fn parse_schedules(s: &str) -> Vec<(&'static str, InnerSchedulePreset)> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| match x.trim().to_ascii_lowercase().as_str() {
            "balanced" => ("balanced", InnerSchedulePreset::Balanced),
            "fast" => ("fast", InnerSchedulePreset::Fast),
            "thm53" => ("thm53", InnerSchedulePreset::Thm53),
            "fixed-rate8" => ("fixed-rate8", InnerSchedulePreset::FixedRate8),
            other => panic!("unknown schedule '{other}'"),
        })
        .collect()
}

fn main() {
    let args = Args::parse();
    let n_logs = parse_usize_list(&args.n_logs);
    let hashes = parse_hashes(&args.hashes);
    let schedules = parse_schedules(&args.schedules);

    let mut entries: Vec<AuditEntry> = Vec::new();
    for &hash in &hashes {
        for &(sched_name, schedule) in &schedules {
            let cfg = PcsBackendConfig {
                hash,
                schedule,
                target_security_bits: args.security_bits,
                castor_log_rows: args.castor_log_rows,
                seed: 20261119,
            };
            for &log_n in &n_logs {
                for &scheme in &PcsScheme::ALL {
                    // Non-Castor schemes do not depend on Castor's inner schedule; emit once under
                    // the first schedule to keep the audit clean and non-redundant.
                    let is_castor =
                        matches!(scheme, PcsScheme::CastorHalf | PcsScheme::CastorQuarter);
                    if !is_castor && sched_name != schedules[0].0 {
                        continue;
                    }
                    let audit = audit_pcs(scheme, log_n, cfg);
                    entries.push(AuditEntry {
                        schedule: if is_castor {
                            sched_name.to_string()
                        } else {
                            "-".to_string()
                        },
                        audit,
                    });
                }
            }
        }
    }

    let mut md = String::new();
    md.push_str(&format!(
        "# Section 7.1 Concrete Security & Parameter Audit (lambda = {}b pure RBR, 0-bit PoW)\n\n",
        args.security_bits
    ));
    md.push_str("| Hash | Schedule | Scheme | log2(N) | Status | Rate | h x k -> n | PoW | RBR (bits) | Setup fail | OOD (bits) | List L_max | Queries | Notes |\n");
    md.push_str("| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |\n");
    for e in &entries {
        let a = &e.audit;
        let status = if a.available {
            "OK".to_string()
        } else {
            format!("N/A ({})", a.na_reason.as_deref().unwrap_or(""))
        };
        let shape = if a.available {
            format!("{}x{}->{}", a.rows, a.cols, a.codeword_cols)
        } else {
            "—".to_string()
        };
        let rbr = if a.available {
            format!("{:.2}", a.achieved_rbr_bits)
        } else {
            "—".to_string()
        };
        let setup = a
            .setup_failure_bits
            .map(|b| format!("2^-{:.1}", b))
            .unwrap_or_else(|| "—".to_string());
        let ood = a
            .commit_ood_bits
            .map(|b| format!("{:.1}", b))
            .unwrap_or_else(|| "—".to_string());
        let qstr = if a.query_counts.is_empty() {
            "—".to_string()
        } else {
            format!("{:?}", a.query_counts)
        };
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            a.hash,
            e.schedule,
            a.display_name,
            a.log_n,
            status,
            a.code_rate,
            shape,
            a.pow_bits,
            rbr,
            setup,
            ood,
            a.commit_binding_list_size,
            qstr,
            a.notes
        ));
    }

    if let Some(json_path) = &args.json_out {
        let json = serde_json::to_string_pretty(&entries).expect("serialize audit JSON");
        std::fs::write(json_path, json).expect("write audit JSON");
        eprintln!("Wrote security audit JSON to {json_path}");
    }
    if let Some(md_path) = &args.md_out {
        std::fs::write(md_path, &md).expect("write audit Markdown");
        eprintln!("Wrote security audit Markdown to {md_path}");
    }
    if args.json_out.is_none() && args.md_out.is_none() {
        print!("{md}");
    }
}
