from .fixtures import DEMO_NAME, demo_rows
from .forest import score_groups
from .inputs import COLUMNS, FIELDS, normalize_rows, split_rows
from .reporting import build_report, table
from .station_advice import (
    BOTH,
    NONE,
    StationAdviceBenchmark,
    coerce_receipt_records,
    derive_limits,
    latest_receipts,
    lock_recommendations,
    parse_time,
    rule_advice_from_report,
    train_station_advisor,
)
from .thresholds import TAIL_SETTING, sensitivity, tail_percentage


SPEC = {
    'columns': COLUMNS,
    'fields': FIELDS,
    'settings': [TAIL_SETTING],
    'modules': {'datasets': '控制条台账', 'runs': '暗房筛查', 'results': '换槽回查单', 'reviews': '班组复核'},
    'limitation': '每份台账适用同一显影槽、同一药液配方和同一取样工序。筛查分数供回查排序，原片放行由班组复测和签核决定。',
    'dataset_name': DEMO_NAME,
    'recommendation': '先查严格档仍越阈的换槽批次，按回查单复测槽液和控制条，再交接宽松档观察项。',
}

RECEIPT_KEYS = (
    'receipts', 'station_receipts', 'advice_receipts', 'receipt_records',
    'feedback', 'feedbacks',
)


def analyze(rows: list[dict], settings: dict | None = None, receipts=None, *args, **options):
    # Tolerate analyze(rows, receipts) as well as the existing analyze(rows, settings).
    if isinstance(settings, list) and receipts is None:
        receipts = settings
        settings = {}
    settings = settings or {}
    domain_settings = dict(settings) if isinstance(settings, dict) else {}

    receipt_records = receipts
    if receipt_records is None:
        for key in RECEIPT_KEYS:
            if key in options:
                receipt_records = options.pop(key)
                break
    if receipt_records is None:
        for key in RECEIPT_KEYS:
            if key in domain_settings:
                receipt_records = domain_settings.pop(key)
                break

    tail_pct = tail_percentage(domain_settings)
    groups = split_rows(normalize_rows(rows))
    scores = score_groups(groups)
    shift_scores = {row['id']: float(score) for row, score in zip(groups['shift'], scores['shift'])}
    bands = sensitivity(scores['reference_cal'], shift_scores, tail_pct)
    report = build_report(groups, shift_scores, bands)

    if receipt_records is not None:
        comparison = attach_receipt_comparison(
            report, groups, receipt_records, **options
        )
        report['station_advice_comparison'] = comparison
        report['advice_comparison'] = comparison
        report['receipt_benchmark'] = comparison
        report['tables'].append(advice_table(comparison))
        report['metrics']['工位建议盲比批次数'] = comparison['batch_count']
        report['metrics']['命中率差区间'] = comparison['total_interval']

    return report


def receipts_visible_before(receipt_records, cutoff):
    if cutoff is None:
        return list(receipt_records or [])
    from .station_advice import _time_rank
    cutoff_rank = _time_rank(cutoff)
    visible = []
    for record in coerce_receipt_records(receipt_records):
        value = None
        for key in ('received_at', 'arrived_at', 'created_at', 'timestamp', 'received_time', '送达时间', '收到时间'):
            if key in record:
                value = record[key]
                break
        if value is None:
            visible.append(record)
            continue
        if _time_rank(value) < cutoff_rank:
            visible.append(record)
    return visible


def attach_receipt_comparison(report, groups, receipt_records, **options):
    shift_rows = groups['shift']
    shift_ids = sorted({row['change_id'] for row in shift_rows})
    shift_start = options.pop('shift_start', None) or options.pop('opened_at', None)
    if shift_start is None and shift_rows:
        shift_start = min(row['sampled_at'] for row in shift_rows)

    history_rows = list(groups['reference_fit']) + list(groups['reference_cal'])
    pre_shift_receipts = receipts_visible_before(receipt_records, shift_start)
    advisor = train_station_advisor(
        history_rows,
        shift_start=shift_start,
        receipts=pre_shift_receipts,
        target_ids=shift_ids,
        n_neighbors=int(options.pop('n_neighbors', 3)),
    )

    paired_as = options.pop('paired_as', BOTH)
    rule_advice = rule_advice_from_report(report, paired_as=paired_as)
    for cid in shift_ids:
        rule_advice.setdefault(cid, NONE)

    limits = derive_limits(groups['reference_fit'])
    locked = lock_recommendations(
        shift_rows,
        advisor=advisor,
        rule_advice=rule_advice,
        limits=limits,
        rule_mode=options.pop('rule_mode', 'legacy'),
        locked_at=shift_start,
    )
    benchmark = StationAdviceBenchmark(locked, receipts=receipt_records)
    result = benchmark.result()
    result['training_batches'] = advisor.trained_on
    result['training_change_ids'] = list(advisor.training_ids)
    result['shift_start'] = shift_start
    result['latest_receipt_count'] = len(latest_receipts(receipt_records))
    return result


ADVICE_LABELS = {
    'change_id': '换槽批次',
    'model_advice_cn': '训练建议',
    'rule_advice_cn': '原规则建议',
    'same_advice': '两套建议相同',
    'bath_status_cn': '配液回执',
    'strip_status_cn': '检片回执',
    'missing': '缺回执工位',
    'difference_min': '该批命中差下限',
    'difference_max': '该批命中差上限',
}


def advice_table(comparison):
    rows = []
    for batch in comparison['batches']:
        rows.append({
            'change_id': batch['change_id'],
            'model_advice_cn': batch['model_advice_cn'],
            'rule_advice_cn': batch['rule_advice_cn'],
            'same_advice': batch['model_advice'] == batch['rule_advice'],
            'bath_status_cn': batch['bath_status_cn'] or '缺',
            'strip_status_cn': batch['strip_status_cn'] or '缺',
            'missing': '、'.join(batch['missing_stations']) or '齐',
            'difference_min': batch['difference_min'],
            'difference_max': batch['difference_max'],
        })
    return table('station_advice_comparison', '工位建议盲比与命中差区间', ADVICE_LABELS, rows)


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    from .station_advice import compat_symbol
    return compat_symbol(name)
