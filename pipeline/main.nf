#!/usr/bin/env nextflow

nextflow.enable.dsl = 2

params.sample_id = null
params.r1 = null
params.r2 = null          // optional for single-end
params.outdir = 'results'
params.threads = 4
params.silva_train = null // SILVA DADA2 assignTaxonomy .fa.gz
params.silva_species = null // optional addSpecies
params.trim_left = 0
params.trim_left_r2 = 0
params.trunc_len = 0      // 0 = auto from DADA2 script (percentile)
params.trunc_len_r2 = 0
params.max_ee = 2
params.max_ee_r2 = 2
params.pipeline_version = '0.1.0'

workflow {
    if (!params.sample_id || !params.r1) {
        error "Required: --sample_id, --r1  (optional --r2 for paired)"
    }

    r1_ch = Channel.fromPath(params.r1, checkIfExists: true)
    r2_ch = params.r2 ? Channel.fromPath(params.r2, checkIfExists: true) : Channel.value(file('NO_R2'))

    reads = r1_ch.combine(r2_ch)

    FASTP(reads)
    DADA2_GENUS(FASTP.out.trimmed, FASTP.out.qc_json)
    WRITE_SUMMARY(DADA2_GENUS.out.genus_tsv, DADA2_GENUS.out.dada_json, FASTP.out.qc_json)
}

process FASTP {
    tag "${params.sample_id}"
    cpus params.threads
    publishDir "${params.outdir}/qc", mode: 'copy', pattern: '*.json'

    input:
    tuple path(r1), path(r2)

    output:
    tuple path("${params.sample_id}_R1.trim.fastq.gz"), path("${params.sample_id}_R2.trim.fastq.gz"), emit: trimmed
    path "${params.sample_id}_fastp.json", emit: qc_json

    script:
    def paired = (r2.getName() != 'NO_R2')
    if (paired) {
        """
        fastp \
          -i "${r1}" -I "${r2}" \
          -o "${params.sample_id}_R1.trim.fastq.gz" \
          -O "${params.sample_id}_R2.trim.fastq.gz" \
          -w ${task.cpus} \
          -j "${params.sample_id}_fastp.json" \
          -h "${params.sample_id}_fastp.html" \
          --detect_adapter_for_pe
        """
    } else {
        """
        fastp \
          -i "${r1}" \
          -o "${params.sample_id}_R1.trim.fastq.gz" \
          -w ${task.cpus} \
          -j "${params.sample_id}_fastp.json" \
          -h "${params.sample_id}_fastp.html"

        # Tiny empty gzip twin; DADA2 treats size<=100 as single-end
        gzip -c /dev/null > "${params.sample_id}_R2.trim.fastq.gz"
        """
    }
}

process DADA2_GENUS {
    tag "${params.sample_id}"
    cpus params.threads
    publishDir "${params.outdir}", mode: 'copy'

    input:
    tuple path(r1), path(r2)
    path qc_json

    output:
    path "genus_relab.tsv", emit: genus_tsv
    path "dada2_stats.json", emit: dada_json

    script:
    def silva = params.silva_train ? "--silva-train ${params.silva_train}" : ""
    def species = params.silva_species ? "--silva-species ${params.silva_species}" : ""
    """
    Rscript ${projectDir}/bin/dada2_genus.R \
      --sample-id "${params.sample_id}" \
      --r1 "${r1}" \
      --r2 "${r2}" \
      --threads ${task.cpus} \
      --trim-left ${params.trim_left} \
      --trim-left-r2 ${params.trim_left_r2} \
      --trunc-len ${params.trunc_len} \
      --trunc-len-r2 ${params.trunc_len_r2} \
      --max-ee ${params.max_ee} \
      --max-ee-r2 ${params.max_ee_r2} \
      --outdir . \
      ${silva} ${species}
    """
}

process WRITE_SUMMARY {
    tag "${params.sample_id}"
    cpus 1
    publishDir "${params.outdir}", mode: 'copy'

    input:
    path genus_tsv
    path dada_json
    path qc_json

    output:
    path "summary.json"

    script:
    """
    python3 ${projectDir}/bin/write_summary.py \
      --sample-id "${params.sample_id}" \
      --run-id "\${RUN_ID:-run-001}" \
      --pipeline-name hiv16s \
      --pipeline-version "${params.pipeline_version}" \
      --genus-tsv "${genus_tsv}" \
      --dada-json "${dada_json}" \
      --fastp-json "${qc_json}" \
      --out summary.json
    """
}
