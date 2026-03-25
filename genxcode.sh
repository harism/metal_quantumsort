#!/bin/bash

#!
#!  genxcode.sh
#!  created by Harri Smatt on 2026-03-31
#!

mkdir -p xcode
cd xcode
cmake -G Xcode ..
