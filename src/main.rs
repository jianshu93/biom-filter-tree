use anyhow::{bail, Context, Result};
use clap::{Arg, Command};
use hdf5::{types::VarLenUnicode, File as H5File};
use log::{info, warn};
use newick::{one_from_string, Newick};
use rayon::prelude::*;
use std::{
    collections::HashSet,
    fs,
    hash::{BuildHasher, Hasher},
    path::{Path, PathBuf},
    str::FromStr,
    time::Instant,
};
use xxhash_rust::xxh3::{xxh3_64, Xxh3};

type NwkTree = newick::NewickTree;

#[derive(Clone, Default)]
struct Xxh3BuildHasher;

struct Xxh3Hasher {
    inner: Xxh3,
}

impl Default for Xxh3Hasher {
    fn default() -> Self {
        Self { inner: Xxh3::new() }
    }
}

impl Hasher for Xxh3Hasher {
    fn write(&mut self, bytes: &[u8]) {
        self.inner.update(bytes);
    }

    fn finish(&self) -> u64 {
        self.inner.digest()
    }
}

impl BuildHasher for Xxh3BuildHasher {
    type Hasher = Xxh3Hasher;

    fn build_hasher(&self) -> Self::Hasher {
        Xxh3Hasher::default()
    }
}

type LeafHashSet = HashSet<u64, Xxh3BuildHasher>;

#[derive(Debug)]
struct BiomCsr {
    observation_ids: Vec<String>,
    sample_ids: Vec<String>,

    // DartUniFrac-style observation-row-wise CSR:
    // rows = observations/features
    // columns = samples
    //
    // Reads:
    // observation/matrix/indptr
    // observation/matrix/indices
    // observation/matrix/data
    indptr: Vec<u64>,
    indices: Vec<u64>,
    data: Vec<f64>,
}

#[derive(Debug)]
struct FilteredBiomCsr {
    observation_ids: Vec<String>,
    sample_ids: Vec<String>,

    // Filtered observation-row-wise CSR.
    indptr: Vec<u64>,
    indices: Vec<u64>,
    data: Vec<f64>,

    total_features_detected: usize,
    features_kept: usize,
    features_filtered: usize,
}

#[derive(Debug)]
struct SampleCscU32 {
    data: Vec<f64>,
    indices: Vec<u32>,
    indptr: Vec<u32>,
}

fn main() -> Result<()> {
    env_logger::init();

    let matches = Command::new("biom-tree-filter")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Remove BIOM features that are absent from a Newick tree")
        .arg(
            Arg::new("tree")
                .help("Input Newick tree file")
                .required(true)
                .index(1),
        )
        .arg(
            Arg::new("biom")
                .help("Input BIOM HDF5 feature table")
                .required(true)
                .index(2),
        )
        .get_matches();

    let tree_path = PathBuf::from(
        matches
            .get_one::<String>("tree")
            .expect("required positional argument: tree"),
    );

    let biom_path = PathBuf::from(
        matches
            .get_one::<String>("biom")
            .expect("required positional argument: biom"),
    );

    let output_path = default_output_path(&biom_path)?;

    let total_start = Instant::now();

    info!("input tree: {}", tree_path.display());
    info!("input BIOM: {}", biom_path.display());
    info!("output BIOM: {}", output_path.display());
    info!("rayon threads: {}", rayon::current_num_threads());

    let tree_start = Instant::now();
    let (tree_leaf_hashes, example_tree_leaf_names) = read_tree_leaf_hash_set(&tree_path)?;
    info!("tree processing completed in {:.2?}", tree_start.elapsed());

    if tree_leaf_hashes.is_empty() {
        bail!("tree contains zero parsed leaf names");
    }

    let biom_start = Instant::now();
    let biom = read_biom_as_observation_csr(&biom_path)?;

    let example_biom_ids: Vec<String> = biom.observation_ids.iter().take(20).cloned().collect();

    info!("example BIOM observation IDs: {:?}", example_biom_ids);
    info!("example tree leaf names: {:?}", example_tree_leaf_names);

    info!("features detected in BIOM: {}", biom.observation_ids.len());
    info!("samples detected in BIOM: {}", biom.sample_ids.len());
    info!("non-zero entries detected in BIOM: {}", biom.data.len());
    info!("BIOM read completed in {:.2?}", biom_start.elapsed());

    let filter_start = Instant::now();
    let filtered = filter_biom_by_tree_leaf_hashes_parallel(biom, &tree_leaf_hashes)?;

    info!("features detected: {}", filtered.total_features_detected);
    info!("features kept: {}", filtered.features_kept);
    info!("features filtered/removed: {}", filtered.features_filtered);
    info!(
        "filtered BIOM dimensions: {} features x {} samples",
        filtered.observation_ids.len(),
        filtered.sample_ids.len()
    );
    info!("filtered BIOM non-zero entries: {}", filtered.data.len());
    info!("filtering completed in {:.2?}", filter_start.elapsed());

    if filtered.features_kept == 0 {
        bail!(
            "zero BIOM features matched tree leaves; refusing to write an empty BIOM. \
             Compare the logged example BIOM observation IDs and example tree leaf names."
        );
    }

    if filtered.data.is_empty() {
        bail!("filtered table has zero non-zero entries; refusing to write an empty BIOM");
    }

    let write_start = Instant::now();
    write_biom_21(&output_path, &filtered)?;

    info!("wrote filtered BIOM: {}", output_path.display());
    info!("write completed in {:.2?}", write_start.elapsed());
    info!("total elapsed time: {:.2?}", total_start.elapsed());

    Ok(())
}

fn default_output_path(input_biom: &Path) -> Result<PathBuf> {
    let parent = input_biom.parent().unwrap_or_else(|| Path::new("."));

    let file_name = input_biom
        .file_name()
        .and_then(|x| x.to_str())
        .context("input BIOM path does not have a valid UTF-8 file name")?;

    let output_name = if let Some(stripped) = file_name.strip_suffix(".biom") {
        format!("{stripped}.filtered.biom")
    } else if let Some(stripped) = file_name.strip_suffix(".h5") {
        format!("{stripped}.filtered.h5")
    } else if let Some(stripped) = file_name.strip_suffix(".hdf5") {
        format!("{stripped}.filtered.hdf5")
    } else {
        format!("{file_name}.filtered.biom")
    };

    Ok(parent.join(output_name))
}

fn read_tree_leaf_hash_set(path: &Path) -> Result<(LeafHashSet, Vec<String>)> {
    let raw_tree_text = fs::read_to_string(path)
        .with_context(|| format!("failed to read Newick tree: {}", path.display()))?;

    info!("raw Newick tree bytes detected: {}", raw_tree_text.len());

    let estimated_leaves = raw_tree_text
        .as_bytes()
        .iter()
        .filter(|&&b| b == b',')
        .count()
        + 1;

    info!("estimated tree leaves from comma count: {}", estimated_leaves);

    let sanitized_tree_text = sanitize_newick_drop_internal_labels_and_comments(&raw_tree_text);

    info!(
        "sanitized Newick tree bytes after removing annotations/internal labels: {}",
        sanitized_tree_text.len()
    );

    let tree: NwkTree = one_from_string(&sanitized_tree_text).with_context(|| {
        format!(
            "failed to parse sanitized Newick tree with newick crate: {}",
            path.display()
        )
    })?;

    let mut leaf_hashes: LeafHashSet =
        HashSet::with_capacity_and_hasher(estimated_leaves, Xxh3BuildHasher);

    let mut example_leaf_names = Vec::<String>::new();
    let mut total_leaf_records = 0usize;
    let mut unnamed_leaf_records = 0usize;
    let mut duplicate_leaf_hashes = 0usize;

    // Same pattern as dartunifrac.rs:
    //
    // for n in t.nodes() {
    //     if t[n].is_leaf() {
    //         t.name(n).map(|s| s.to_owned()).unwrap_or_else(|| format!("L{n}"))
    //     }
    // }
    for n in tree.nodes() {
        if tree[n].is_leaf() {
            total_leaf_records += 1;

            let name = tree.name(n).map(|s| s.to_owned()).unwrap_or_else(|| {
                unnamed_leaf_records += 1;
                format!("L{n}")
            });

            if example_leaf_names.len() < 20 {
                example_leaf_names.push(name.clone());
            }

            let h = xxh3_64(name.as_bytes());

            if !leaf_hashes.insert(h) {
                duplicate_leaf_hashes += 1;
            }
        }
    }

    info!("tree leaves detected by node traversal: {}", total_leaf_records);
    info!(
        "unnamed tree leaves assigned synthetic names: {}",
        unnamed_leaf_records
    );
    info!("unique tree leaf hashes kept: {}", leaf_hashes.len());
    info!("example tree leaf names: {:?}", example_leaf_names);

    if duplicate_leaf_hashes > 0 {
        warn!(
            "duplicate tree leaf hashes detected: {}. Usually duplicate leaf names; rarely possible xxHash64 collisions.",
            duplicate_leaf_hashes
        );
    }

    Ok((leaf_hashes, example_leaf_names))
}

/// Sanitize Newick before passing it to the `newick` crate.
///
/// Removes:
/// - bracket annotations/comments, e.g. `[&R]`, `[foo=bar]`
/// - internal-node labels immediately after `)`, e.g. `(A,B)node1:0.1`
///
/// Leaf labels are preserved.
fn sanitize_newick_drop_internal_labels_and_comments(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'[' => {
                i += 1;
                let mut depth = 1usize;

                while i < bytes.len() && depth > 0 {
                    match bytes[i] {
                        b'[' => depth += 1,
                        b']' => depth -= 1,
                        _ => {}
                    }

                    i += 1;
                }
            }

            b')' => {
                out.push(')');
                i += 1;

                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }

                if i < bytes.len() && bytes[i] == b'\'' {
                    i += 1;

                    while i < bytes.len() {
                        if bytes[i] == b'\'' {
                            if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                                i += 2;
                                continue;
                            }

                            i += 1;
                            break;
                        }

                        i += 1;
                    }
                } else {
                    while i < bytes.len() {
                        let c = bytes[i];

                        if c.is_ascii_whitespace()
                            || matches!(c, b':' | b',' | b')' | b'(' | b';' | b'[')
                        {
                            break;
                        }

                        i += 1;
                    }
                }
            }

            _ => {
                out.push(bytes[i] as char);
                i += 1;
            }
        }
    }

    out
}

fn read_biom_as_observation_csr(path: &Path) -> Result<BiomCsr> {
    let f = H5File::open(path)
        .with_context(|| format!("failed to open BIOM file: {}", path.display()))?;

    let observation_ids =
        read_utf8_dataset(&f, "observation/ids").context("BIOM missing observation/ids")?;

    let sample_ids = read_utf8_dataset(&f, "sample/ids").context("BIOM missing sample/ids")?;

    let n_obs = observation_ids.len();
    let n_samples = sample_ids.len();

    info!(
        "reading observation/matrix as CSR, matching dartunifrac.rs: {} observations/features x {} samples",
        n_obs, n_samples
    );

    let indptr = read_u64_dataset_flexible(
        &f,
        &["observation/matrix/indptr", "observation/indptr"],
    )?;

    let indices = read_u64_dataset_flexible(
        &f,
        &["observation/matrix/indices", "observation/indices"],
    )?;

    let data = read_f64_dataset_flexible(
        &f,
        &["observation/matrix/data", "observation/data"],
    )?;

    validate_observation_csr(n_obs, n_samples, &indptr, &indices, &data)?;

    Ok(BiomCsr {
        observation_ids,
        sample_ids,
        indptr,
        indices,
        data,
    })
}

fn validate_observation_csr(
    n_obs: usize,
    n_samples: usize,
    indptr: &[u64],
    indices: &[u64],
    data: &[f64],
) -> Result<()> {
    if indptr.len() != n_obs + 1 {
        bail!(
            "invalid observation CSR: indptr length {} != observation count {} + 1",
            indptr.len(),
            n_obs
        );
    }

    if indices.len() != data.len() {
        bail!(
            "invalid observation CSR: indices length {} != data length {}",
            indices.len(),
            data.len()
        );
    }

    let nnz = data.len();

    if indptr[0] != 0 {
        bail!(
            "invalid observation CSR: indptr[0] is {}, expected 0",
            indptr[0]
        );
    }

    if indptr[n_obs] as usize != nnz {
        bail!(
            "invalid observation CSR: final indptr {} != nnz {}",
            indptr[n_obs],
            nnz
        );
    }

    for row in 0..n_obs {
        if indptr[row] > indptr[row + 1] {
            bail!(
                "invalid observation CSR: indptr decreases at row {}: {} > {}",
                row,
                indptr[row],
                indptr[row + 1]
            );
        }
    }

    for &sample_idx in indices {
        if sample_idx as usize >= n_samples {
            bail!(
                "invalid observation CSR: sample index {} out of bounds for {} samples",
                sample_idx,
                n_samples
            );
        }
    }

    Ok(())
}

fn read_utf8_dataset(f: &H5File, path: &str) -> Result<Vec<String>> {
    Ok(f.dataset(path)
        .with_context(|| format!("missing string dataset: {path}"))?
        .read_1d::<VarLenUnicode>()
        .with_context(|| format!("failed reading UTF-8 dataset: {path}"))?
        .into_iter()
        .map(|v| v.as_str().to_owned())
        .collect())
}

fn try_read_u64_dataset_flexible(f: &H5File, paths: &[&str]) -> Result<Option<Vec<u64>>> {
    for path in paths {
        if let Ok(ds) = f.dataset(path) {
            if let Ok(v) = ds.read_raw::<u64>() {
                return Ok(Some(v.to_vec()));
            }

            if let Ok(v) = ds.read_raw::<i64>() {
                return v
                    .into_iter()
                    .map(|x| {
                        if x < 0 {
                            bail!("negative value found in integer dataset {path}: {x}");
                        }

                        Ok(x as u64)
                    })
                    .collect::<Result<Vec<u64>>>()
                    .map(Some);
            }

            if let Ok(v) = ds.read_raw::<u32>() {
                return Ok(Some(v.into_iter().map(|x| x as u64).collect()));
            }

            if let Ok(v) = ds.read_raw::<i32>() {
                return v
                    .into_iter()
                    .map(|x| {
                        if x < 0 {
                            bail!("negative value found in integer dataset {path}: {x}");
                        }

                        Ok(x as u64)
                    })
                    .collect::<Result<Vec<u64>>>()
                    .map(Some);
            }

            bail!("found dataset {path}, but could not read it as an integer vector");
        }
    }

    Ok(None)
}

fn read_u64_dataset_flexible(f: &H5File, paths: &[&str]) -> Result<Vec<u64>> {
    match try_read_u64_dataset_flexible(f, paths)? {
        Some(v) => Ok(v),
        None => bail!("could not find/read any integer datasets: {:?}", paths),
    }
}

fn read_f64_dataset_flexible(f: &H5File, paths: &[&str]) -> Result<Vec<f64>> {
    for path in paths {
        if let Ok(ds) = f.dataset(path) {
            if let Ok(v) = ds.read_raw::<f64>() {
                return Ok(v.to_vec());
            }

            if let Ok(v) = ds.read_raw::<f32>() {
                return Ok(v.into_iter().map(|x| x as f64).collect());
            }

            if let Ok(v) = ds.read_raw::<u64>() {
                return Ok(v.into_iter().map(|x| x as f64).collect());
            }

            if let Ok(v) = ds.read_raw::<i64>() {
                return Ok(v.into_iter().map(|x| x as f64).collect());
            }

            if let Ok(v) = ds.read_raw::<u32>() {
                return Ok(v.into_iter().map(|x| x as f64).collect());
            }

            if let Ok(v) = ds.read_raw::<i32>() {
                return Ok(v.into_iter().map(|x| x as f64).collect());
            }

            bail!("found dataset {path}, but could not read it as a numeric vector");
        }
    }

    bail!("could not find/read any numeric datasets: {:?}", paths)
}

fn filter_biom_by_tree_leaf_hashes_parallel(
    biom: BiomCsr,
    tree_leaf_hashes: &LeafHashSet,
) -> Result<FilteredBiomCsr> {
    let total_features = biom.observation_ids.len();

    info!(
        "starting parallel feature lookup over {} detected BIOM features",
        total_features
    );

    let decision_start = Instant::now();

    let row_decisions: Result<Vec<(bool, usize)>> = (0..total_features)
        .into_par_iter()
        .map(|row_idx| {
            let feature_id = &biom.observation_ids[row_idx];
            let feature_hash = xxh3_64(feature_id.as_bytes());

            let start = biom.indptr[row_idx] as usize;
            let end = biom.indptr[row_idx + 1] as usize;

            if end < start || end > biom.indices.len() || end > biom.data.len() {
                bail!(
                    "invalid BIOM CSR row offsets for row {}: start={}, end={}",
                    row_idx,
                    start,
                    end
                );
            }

            let keep = tree_leaf_hashes.contains(&feature_hash);
            let row_nnz = if keep { end - start } else { 0 };

            Ok((keep, row_nnz))
        })
        .collect();

    let row_decisions = row_decisions?;

    info!(
        "parallel feature lookup completed in {:.2?}",
        decision_start.elapsed()
    );

    let features_kept = row_decisions.iter().filter(|(keep, _)| *keep).count();
    let features_filtered = total_features - features_kept;
    let kept_nnz: usize = row_decisions.iter().map(|(_, nnz)| *nnz).sum();

    info!("features detected before filtering: {}", total_features);
    info!("features kept after tree-leaf match: {}", features_kept);
    info!("features filtered because absent from tree: {}", features_filtered);
    info!("non-zero entries kept after filtering: {}", kept_nnz);

    let copy_start = Instant::now();

    let mut kept_ids = Vec::with_capacity(features_kept);
    let mut kept_indptr = Vec::with_capacity(features_kept + 1);
    let mut kept_indices = Vec::with_capacity(kept_nnz);
    let mut kept_data = Vec::with_capacity(kept_nnz);

    kept_indptr.push(0);

    for row_idx in 0..total_features {
        let keep = row_decisions[row_idx].0;

        if !keep {
            continue;
        }

        let start = biom.indptr[row_idx] as usize;
        let end = biom.indptr[row_idx + 1] as usize;

        kept_ids.push(biom.observation_ids[row_idx].clone());
        kept_indices.extend_from_slice(&biom.indices[start..end]);
        kept_data.extend_from_slice(&biom.data[start..end]);
        kept_indptr.push(kept_indices.len() as u64);
    }

    info!(
        "CSR row copy for kept features completed in {:.2?}",
        copy_start.elapsed()
    );

    Ok(FilteredBiomCsr {
        observation_ids: kept_ids,
        sample_ids: biom.sample_ids,
        indptr: kept_indptr,
        indices: kept_indices,
        data: kept_data,
        total_features_detected: total_features,
        features_kept,
        features_filtered,
    })
}

fn write_biom_21(path: &Path, biom: &FilteredBiomCsr) -> Result<()> {
    let f = H5File::create(path)
        .with_context(|| format!("failed to create output BIOM file: {}", path.display()))?;

    write_biom_root_attrs(&f, biom)?;

    let observation = f.create_group("observation")?;
    let sample = f.create_group("sample")?;

    let observation_matrix = observation.create_group("matrix")?;
    let sample_matrix = sample.create_group("matrix")?;

    let obs_ids = to_varlen_unicode(&biom.observation_ids)?;
    let sample_ids = to_varlen_unicode(&biom.sample_ids)?;

    observation
        .new_dataset_builder()
        .with_data(&obs_ids)
        .create("ids")?;

    sample
        .new_dataset_builder()
        .with_data(&sample_ids)
        .create("ids")?;

    observation.create_group("metadata")?;
    observation.create_group("group-metadata")?;
    sample.create_group("metadata")?;
    sample.create_group("group-metadata")?;

    info!(
        "converting observation/matrix CSR indptr and indices to u32 for unifrac-binaries compatibility"
    );

    let obs_csr_indptr = u64_to_u32_vec(&biom.indptr, "observation/matrix/indptr")?;
    let obs_csr_indices = u64_to_u32_vec(&biom.indices, "observation/matrix/indices")?;

    info!(
        "writing observation/matrix as CSR u32: observations={}, samples={}, indptr_len={}, nnz={}",
        biom.observation_ids.len(),
        biom.sample_ids.len(),
        obs_csr_indptr.len(),
        biom.data.len()
    );

    observation_matrix
        .new_dataset_builder()
        .with_data(&biom.data)
        .create("data")?;

    observation_matrix
        .new_dataset_builder()
        .with_data(&obs_csr_indices)
        .create("indices")?;

    observation_matrix
        .new_dataset_builder()
        .with_data(&obs_csr_indptr)
        .create("indptr")?;

    info!("building sample/matrix CSC u32");

    let csc_start = Instant::now();

    let sample_csc = build_sample_csc_from_observation_csr_u32(
        biom.observation_ids.len(),
        biom.sample_ids.len(),
        &biom.indptr,
        &biom.indices,
        &biom.data,
    )?;

    info!("sample/matrix CSC build completed in {:.2?}", csc_start.elapsed());

    info!(
        "writing sample/matrix as CSC u32: samples={}, observations={}, indptr_len={}, nnz={}",
        biom.sample_ids.len(),
        biom.observation_ids.len(),
        sample_csc.indptr.len(),
        sample_csc.data.len()
    );

    sample_matrix
        .new_dataset_builder()
        .with_data(&sample_csc.data)
        .create("data")?;

    sample_matrix
        .new_dataset_builder()
        .with_data(&sample_csc.indices)
        .create("indices")?;

    sample_matrix
        .new_dataset_builder()
        .with_data(&sample_csc.indptr)
        .create("indptr")?;

    info!(
        "BIOM write summary: observation/matrix indptr={}, sample/matrix indptr={}, nnz={}",
        obs_csr_indptr.len(),
        sample_csc.indptr.len(),
        biom.data.len()
    );

    Ok(())
}

fn build_sample_csc_from_observation_csr_u32(
    n_obs: usize,
    n_samples: usize,
    csr_indptr: &[u64],
    csr_indices: &[u64],
    csr_data: &[f64],
) -> Result<SampleCscU32> {
    if csr_indptr.len() != n_obs + 1 {
        bail!(
            "invalid observation CSR indptr length: {} != observations + 1 = {}",
            csr_indptr.len(),
            n_obs + 1
        );
    }

    if csr_indices.len() != csr_data.len() {
        bail!(
            "invalid observation CSR: indices length {} != data length {}",
            csr_indices.len(),
            csr_data.len()
        );
    }

    if n_obs > u32::MAX as usize {
        bail!("number of observations exceeds u32 range: {}", n_obs);
    }

    if n_samples > u32::MAX as usize {
        bail!("number of samples exceeds u32 range: {}", n_samples);
    }

    let nnz = csr_data.len();

    if nnz > u32::MAX as usize {
        bail!("number of nonzero entries exceeds u32 range: {}", nnz);
    }

    let mut sample_counts = vec![0usize; n_samples];

    for &sample_idx in csr_indices {
        let sample_idx = sample_idx as usize;

        if sample_idx >= n_samples {
            bail!(
                "sample index {} out of bounds for {} samples",
                sample_idx,
                n_samples
            );
        }

        sample_counts[sample_idx] += 1;
    }

    let mut csc_indptr_u64 = Vec::with_capacity(n_samples + 1);
    csc_indptr_u64.push(0u64);

    for &count in &sample_counts {
        let next = csc_indptr_u64.last().copied().unwrap() + count as u64;
        csc_indptr_u64.push(next);
    }

    let mut next_pos: Vec<usize> = csc_indptr_u64[..n_samples]
        .iter()
        .map(|&x| x as usize)
        .collect();

    let mut csc_indices_u64 = vec![0u64; nnz];
    let mut csc_data = vec![0f64; nnz];

    for obs_idx in 0..n_obs {
        let start = csr_indptr[obs_idx] as usize;
        let end = csr_indptr[obs_idx + 1] as usize;

        if end < start || end > csr_indices.len() || end > csr_data.len() {
            bail!(
                "invalid CSR row offsets for observation {}: start={}, end={}",
                obs_idx,
                start,
                end
            );
        }

        for p in start..end {
            let sample_idx = csr_indices[p] as usize;
            let dest = next_pos[sample_idx];

            csc_indices_u64[dest] = obs_idx as u64;
            csc_data[dest] = csr_data[p];

            next_pos[sample_idx] += 1;
        }
    }

    Ok(SampleCscU32 {
        data: csc_data,
        indices: u64_to_u32_vec(&csc_indices_u64, "sample/matrix/indices")?,
        indptr: u64_to_u32_vec(&csc_indptr_u64, "sample/matrix/indptr")?,
    })
}

fn u64_to_u32_vec(values: &[u64], name: &str) -> Result<Vec<u32>> {
    values
        .iter()
        .map(|&x| {
            if x > u32::MAX as u64 {
                bail!("{name} value exceeds u32 range: {x}");
            }

            Ok(x as u32)
        })
        .collect()
}

fn write_biom_root_attrs(f: &H5File, biom: &FilteredBiomCsr) -> Result<()> {
    write_scalar_string_attr(f, "id", "filtered")?;
    write_scalar_string_attr(f, "type", "OTU table")?;
    write_scalar_string_attr(f, "format-url", "http://biom-format.org")?;
    write_format_version_attr_i64(f)?;
    write_scalar_string_attr(f, "generated-by", "biom-tree-filter")?;
    write_scalar_string_attr(f, "creation-date", &chrono::Utc::now().to_rfc3339())?;
    write_shape_attr_i64(f, biom.observation_ids.len(), biom.sample_ids.len())?;
    write_nnz_attr_i64(f, biom.data.len())?;

    Ok(())
}

fn to_varlen_unicode(values: &[String]) -> Result<Vec<VarLenUnicode>> {
    values
        .iter()
        .map(|s| {
            VarLenUnicode::from_str(s)
                .with_context(|| format!("failed converting string to HDF5 UTF-8: {s}"))
        })
        .collect()
}

fn write_scalar_string_attr(obj: &hdf5::Location, name: &str, value: &str) -> Result<()> {
    let v = VarLenUnicode::from_str(value)
        .with_context(|| format!("failed to create HDF5 string attribute {name}"))?;

    obj.new_attr::<VarLenUnicode>()
        .create(name)?
        .write_scalar(&v)?;

    Ok(())
}

fn write_format_version_attr_i64(f: &H5File) -> Result<()> {
    let version: [i64; 2] = [2, 1];

    f.new_attr::<i64>()
        .shape([2])
        .create("format-version")?
        .write(&version)?;

    Ok(())
}

fn write_shape_attr_i64(f: &H5File, n_obs: usize, n_samples: usize) -> Result<()> {
    if n_obs > i64::MAX as usize || n_samples > i64::MAX as usize {
        bail!(
            "BIOM shape exceeds i64 range: observations={}, samples={}",
            n_obs,
            n_samples
        );
    }

    let shape: [i64; 2] = [n_obs as i64, n_samples as i64];

    f.new_attr::<i64>()
        .shape([2])
        .create("shape")?
        .write(&shape)?;

    Ok(())
}

fn write_nnz_attr_i64(f: &H5File, nnz: usize) -> Result<()> {
    if nnz > i64::MAX as usize {
        bail!("BIOM nnz exceeds i64 range: {}", nnz);
    }

    let nnz = nnz as i64;

    f.new_attr::<i64>()
        .create("nnz")?
        .write_scalar(&nnz)?;

    Ok(())
}