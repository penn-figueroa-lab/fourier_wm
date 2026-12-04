import io
import struct
import numpy as np
import pytest
from fourier.process_io import _read,_send
from fourier.legacy_maze import _read as previous_read,_send as previous_send


@pytest.mark.parametrize('sender,reader',[(_send,previous_read),(previous_send,_read),(_send,_read)])
def test_simulator_transport_preserves_the_existing_wire_format(sender,reader):
    value=dict(state=np.arange(71,dtype=np.float64),pixels=np.arange(84*84*3,dtype=np.uint8).reshape(84,84,3),metadata='state-reset')
    stream=io.BytesIO();sender(stream,value);stream.seek(0);actual=reader(stream)
    np.testing.assert_array_equal(actual['state'],value['state'])
    np.testing.assert_array_equal(actual['pixels'],value['pixels'])
    assert actual['metadata']==value['metadata']


def test_short_stream_and_oversized_message_fail():
    with pytest.raises(EOFError):_read(io.BytesIO(b'\0'))
    with pytest.raises(ValueError):_read(io.BytesIO(struct.pack('!Q',4*1024*1024+1)))
