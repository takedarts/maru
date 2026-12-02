from libc.stdint cimport int32_t
from libcpp cimport bool
from libcpp.string cimport string
from libcpp.vector cimport vector
from pyx.board cimport Board
from pyx.candidate cimport Candidate
from pyx.inference cimport InferenceProcessor
from pyx.move cimport Move


cdef extern from "cpp/Player.h" namespace "deepgo":
    cdef cppclass Player:
        Player(
            InferenceProcessor* processor, int32_t threads, int32_t maxVisits,
            int32_t width, int32_t height, float komi, int32_t rule, bool superko,
            float pucbConstantInit, float pucbConstantBase,
            float pucbMinVisitsRate) except +
        void initialize(const Board* board, int32_t color) except + nogil
        void play(Move move) except + nogil
        int32_t getCaptured(int32_t color)
        Candidate getPassCandidate() nogil
        void getPredictedTerritories(float* territories) nogil
        float getPredictedScore() nogil
        void startEvaluation(
            int32_t color, bool equally, int32_t candidateWidth,
            float temperature, float noise) except + nogil
        void waitEvaluation(int32_t visits, float timeout, bool stop) except + nogil
        vector[Candidate] getCandidates() nogil
        int32_t getColor()
        bool isRepeatedBoard(const Board* board) except + nogil
        void copyBoardTo(Board* board)
        string toString()
