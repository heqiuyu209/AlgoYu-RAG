import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock,patch
import sys

import numpy as np
import pytest

from learning_os.hoj.video_worker import transcribe, run_resident, clean_asr_segment, DECODER_HOTWORDS, VideoFailure


def request():
    return dict(startMs=60000,endMs=80000,modelPath='/local-model',modelHash='a'*64,language='auto')


def test_domain_terms_only_guide_local_decoder_and_never_become_a_transcript(monkeypatch):
    segment=SimpleNamespace(start=5.2,end=8.4,text='  Actual spoken material.  ')
    model=MagicMock();model.transcribe.return_value=([segment],SimpleNamespace(language='en'))
    factory=MagicMock(return_value=model)
    monkeypatch.setitem(sys.modules,'faster_whisper',SimpleNamespace(WhisperModel=factory))
    with patch('learning_os.hoj.video_worker.decode',return_value=np.array([.2,.3],dtype=np.float32)):
        result=transcribe(17,request(),dict(durationMs=80000))
    assert result['segments']==[dict(startMs=65200,endMs=68400,text='Actual spoken material.')]
    assert '前缀和' in DECODER_HOTWORDS and 'Dijkstra' in DECODER_HOTWORDS
    assert model.transcribe.call_args.kwargs['hotwords']==DECODER_HOTWORDS
    assert model.transcribe.call_args.kwargs['vad_filter'] is True
    assert model.transcribe.call_args.kwargs['temperature']==(0.0, 0.2, 0.4)
    assert model.transcribe.call_args.kwargs['compression_ratio_threshold']==2.2
    assert model.transcribe.call_args.kwargs['no_speech_threshold']==0.6
    assert model.transcribe.call_args.kwargs['repetition_penalty']==1.15
    assert model.transcribe.call_args.kwargs['no_repeat_ngram_size']==4
    assert factory.call_args.kwargs['local_files_only'] is True
    assert factory.call_args.kwargs['device']=='cpu' and factory.call_args.kwargs['compute_type']=='int8'
    assert '前缀和' not in result['segments'][0]['text']


def test_clean_asr_segment_drops_hallucination_loops_and_preserves_numbers():
    assert clean_asr_segment('远远远远远远远远远远') == ''
    assert clean_asr_segment('远远远远远远远远 这是堆优化 Dijkstra') == '这是堆优化 Dijkstra'
    loop = ', '.join(['Dijkstra, Bellman-Ford, Fenwick'] * 6)
    assert clean_asr_segment(loop) == ''
    assert clean_asr_segment('模数取 1000000007 和 998244353') == '模数取 1000000007 和 998244353'
    assert clean_asr_segment('我们看这个 Dijkstra 算法') == '我们看这个 Dijkstra 算法'


def test_exact_silence_is_an_empty_checkpoint_and_never_prompts_a_decoder(monkeypatch):
    factory=MagicMock();monkeypatch.setitem(sys.modules,'faster_whisper',SimpleNamespace(WhisperModel=factory))
    with patch('learning_os.hoj.video_worker.decode',return_value=np.zeros(16000,dtype=np.float32)):
        result=transcribe(17,request(),dict(durationMs=80000))
    assert result['segments']==[] and result['language']=='und';factory.assert_not_called()


def test_nonfinite_or_overlapping_model_clocks_cannot_produce_partial_success(monkeypatch):
    factory=MagicMock();monkeypatch.setitem(sys.modules,'faster_whisper',SimpleNamespace(WhisperModel=factory))
    for values in [[SimpleNamespace(start=float('nan'),end=5,text='x')],
                   [SimpleNamespace(start=1,end=5,text='x'),SimpleNamespace(start=4,end=6,text='y')]]:
        factory.return_value.transcribe.return_value=(values,SimpleNamespace(language='en'))
        with patch('learning_os.hoj.video_worker.decode',return_value=np.array([.2],dtype=np.float32)):
            with pytest.raises(VideoFailure) as error:transcribe(17,request(),dict(durationMs=80000))
        assert error.value.code=='VIDEO_ASR_FAILED'


def test_resident_worker_loads_whisper_model_once_across_slices(monkeypatch):
    model = MagicMock()
    model.transcribe.side_effect = [
        ([SimpleNamespace(start=1.0, end=2.0, text='第一段 前缀和')], SimpleNamespace(language='zh')),
        ([SimpleNamespace(start=0.5, end=2.5, text='远远远远远远远远远远 第二段 差分')], SimpleNamespace(language='zh')),
    ]
    factory = MagicMock(return_value=model)
    monkeypatch.setitem(sys.modules, 'faster_whisper', SimpleNamespace(WhisperModel=factory))
    messages = [
        {'action': 'init', 'sourceFd': 17, 'assetId': 'a'*32, 'sourceHash': 'b'*64, 'byteLength': 200,
         'modelPath': '/local-model', 'modelHash': 'c'*64},
        {'action': 'transcribe', 'startMs': 0, 'endMs': 30000, 'language': 'zh'},
        {'action': 'transcribe', 'startMs': 30000, 'endMs': 60000, 'language': 'zh'},
        {'action': 'transcribe', 'startMs': 60000, 'endMs': 85000, 'language': 'zh'},
        {'action': 'close'},
    ]
    stdin = io.BytesIO(b''.join((json.dumps(m) + '\n').encode('utf-8') for m in messages))
    stdout = io.BytesIO()
    with patch('learning_os.hoj.video_worker.probe', return_value={'durationMs': 85000}), \
         patch('learning_os.hoj.video_worker.decode', side_effect=[
             np.zeros(16000, dtype=np.float32),
             np.array([0.2, 0.3], dtype=np.float32),
             np.array([0.1, 0.2], dtype=np.float32),
         ]) as decode_mock:
        run_resident(stdin=stdin, stdout=stdout)
    lines = [json.loads(line) for line in stdout.getvalue().decode('utf-8').splitlines()]
    assert lines[0] == {'ready': True, 'durationMs': 85000}
    assert lines[1]['segments'] == [] and lines[1]['language'] == 'und'
    assert lines[2]['segments'] == [{'startMs': 31000, 'endMs': 32000, 'text': '第一段 前缀和'}]
    assert lines[3]['segments'] == [{'startMs': 60500, 'endMs': 62500, 'text': '第二段 差分'}]
    assert len(lines) == 4
    assert factory.call_count == 1
    assert decode_mock.call_count == 3
    assert model.transcribe.call_count == 2
    assert model.transcribe.call_args.kwargs['hotwords'] == DECODER_HOTWORDS
    assert model.transcribe.call_args.kwargs['vad_filter'] is True
