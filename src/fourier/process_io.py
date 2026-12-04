"""Length-prefixed messages between trusted, isolated simulator processes.

This transport has no environment or controller dependencies. Protocol4 and
the8-byte network-order length preserve the established worker wire format.
"""
import pickle
import struct


def _send(stream,value):
    payload=pickle.dumps(value,protocol=4)
    stream.write(struct.pack('!Q',len(payload))+payload)
    stream.flush()


def _read(stream):
    def exact(count):
        data=bytearray()
        while len(data)<count:
            block=stream.read(count-len(data))
            if not block:raise EOFError('Simulator worker closed its message stream; inspect its stderr log')
            data.extend(block)
        return bytes(data)
    count=struct.unpack('!Q',exact(8))[0]
    if count>4*1024*1024:raise ValueError('Invalid simulator worker message size')
    return pickle.loads(exact(count))
