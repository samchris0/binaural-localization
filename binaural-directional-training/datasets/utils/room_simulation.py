import pyroomacoustics as pra

ROOM_DIM = (6.0, 5.0, 3.0)
SAMPLE_RATE = 16000

def create_room(rt60,room_dim=ROOM_DIM,fs=SAMPLE_RATE):
    if rt60 == 0:
        return pra.ShoeBox(            
            room_dim,
            fs=fs,
            materials=pra.Material(1.0),
            max_order=0
        )
    
    absorption, max_order = pra.inverse_sabine(
        rt60, room_dim
    )

    return pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=pra.Material(absorption),
        max_order=max_order
    )