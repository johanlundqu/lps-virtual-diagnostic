# -*- coding: utf-8 -*-
"""
Created on Sat Apr 20 18:29:04 2024

@author: johlun
"""

import whisper
import os

os.chdir('C:\\Users\\johlun\\Downloads')

model = whisper.load_model("medium")
result = model.transcribe("ZOOM0013.MP3",verbose=True,language='Swedish')
print(result["text"])

f=open('transcript0503_ZOOM0013.txt','w')
f.write(result['text'])
f.close()