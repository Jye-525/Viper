#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/function.h>
#include "sendRecvWeights.h"
#include "AsyncSaveModel.h"
#include "LoadModelThread.h"
#include "ModelThread.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(viper, m) {
    // viper.initialize and viper.finalize can only be called once in consumer side. 
    // If you use CLoadModelThread, you don't need to call them. 
    m.def("initialize", &initialize, "element_nums"_a, nb::call_guard<nb::gil_scoped_release>());
    m.def("finalize", &finalize, nb::call_guard<nb::gil_scoped_release>());

    m.def("send_wts", &send_wts, "wts_lst"_a, "dst_rank"_a, nb::call_guard<nb::gil_scoped_release>());
    m.def("recv_wts", &recv_wts, "src_rank"_a, "original_wts_lst"_a, nb::call_guard<nb::gil_scoped_release>());

    m.def("write_wts_file", &write_wts_file, "wts_lst"_a, "wts_names"_a, "file_name"_a, nb::call_guard<nb::gil_scoped_release>());
    m.def("read_wts_file", &read_wts_file, "file_name"_a, "wts_names"_a, "original_wts_lst"_a, nb::call_guard<nb::gil_scoped_release>()); 

    m.def("send_wts_gpu", &send_wts_gpu, "wts_lst"_a, "dst_rank"_a, nb::call_guard<nb::gil_scoped_release>());
    m.def("recv_wts_gpu", &recv_wts_gpu, "src_rank"_a, "original_wts_lst"_a, nb::call_guard<nb::gil_scoped_release>());

    nb::class_<CAsyncSaveModel>(m, "CAsyncSaveModel")
        .def(nb::init<const std::string&, int, const std::string&, int, bool>())
        .def("start_thread", &CAsyncSaveModel::startThread, nb::call_guard<nb::gil_scoped_release>())
        .def("join_thread", &CAsyncSaveModel::joinThread, nb::call_guard<nb::gil_scoped_release>())
        .def("save_weights", &CAsyncSaveModel::save_weights, "idx"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("save_weights_gpu", &CAsyncSaveModel::save_weights_gpu, "idx"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("done", &CAsyncSaveModel::Done, nb::call_guard<nb::gil_scoped_release>());


    nb::class_<CLoadModelThread>(m, "CLoadModelThread")
        .def(nb::init<const std::string&, int, int>())
        .def("reg_start_callback", &CLoadModelThread::regStartCb, "start_cb"_a)
        .def("reg_update_callback", &CLoadModelThread::regModelUpdateCb, "update_cb"_a)
        .def("start_thread", &CLoadModelThread::startThread, nb::call_guard<nb::gil_scoped_release>())
        .def("join_thread", &CLoadModelThread::joinThread, nb::call_guard<nb::gil_scoped_release>());

    
    nb::class_<CModelThread>(m, "CModelThread")
        .def(nb::init<int, int>())
        .def("reg_update_callback", &CModelThread::regModelUpdateCb, "update_cb"_a)
        .def("start_thread", &CModelThread::startThread, nb::call_guard<nb::gil_scoped_release>())
        .def("join_thread", &CModelThread::joinThread, nb::call_guard<nb::gil_scoped_release>());
}