#!/usr/bin/env nextflow
/*
 * Binder design funnel, sharded for a cluster.
 *
 * The funnel's wide end is embarrassingly parallel: backbone generation and
 * docking are independent per seed. This splits that work into shards, runs
 * ProteinMPNN per shard, then merges and applies the gates once over the
 * pooled population, so attrition statistics stay global rather than
 * per-shard.
 *
 * NOT EXECUTED in the environment this was developed in (no Nextflow on the
 * dev box) - it is provided for Slurm/cloud portability and should be run on
 * a toy shard count before being trusted.
 *
 *   nextflow run main.nf -profile slurm --target pdl1 --n_backbones 10000
 */

nextflow.enable.dsl = 2

params.target       = 'pdl1'
params.n_backbones  = 10000
params.shards       = 20
params.n_seq        = 4
params.n_final      = 5
params.outdir       = 'results'
params.seed         = 20261231

process SHARD_DESIGN {
    tag "shard ${idx}"
    cpus 4
    memory '8 GB'
    time '4h'

    input:
    tuple val(idx), val(seed0), val(count)

    output:
    path "shard_${idx}.json"

    script:
    """
    python /app/run_pipeline.py \
        --target ${params.target} \
        -n ${count} \
        --seed ${seed0} \
        --n-seq ${params.n_seq} \
        --workers ${task.cpus} \
        --outdir shard_${idx} \
        --emit-records shard_${idx}.json
    """
}

process MERGE_AND_GATE {
    publishDir params.outdir, mode: 'copy'
    cpus 2
    memory '8 GB'

    input:
    path shards

    output:
    path "report.txt"
    path "report.html"
    path "funnel.json"
    path "designs/*"

    script:
    """
    python /app/merge_shards.py --target ${params.target} \
        --n-final ${params.n_final} --out . ${shards}
    """
}

workflow {
    def per = (params.n_backbones / params.shards) as int
    shards = Channel.of(0..<params.shards).map { i ->
        tuple(i, params.seed + i * per * 10, per)
    }
    SHARD_DESIGN(shards) | collect | MERGE_AND_GATE
}
