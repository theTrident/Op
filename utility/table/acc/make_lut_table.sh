rm -rf build
mkdir build
cd  build
cmake -DBACK_END_DB210=True ..
make -j16
echo "copy cpython lib to '../../../lib/' "
mv *.so ../../../../lib/
cd ../