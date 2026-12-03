from PySide6.QtWidgets import *
from PySide6.QtCore import *
from PySide6.QtGui import *
import pyqtgraph as pg
import os
import pytnbs as tnbs
import pandas as pd
import numpy as np
import scipy as sp
import sklearn as sk
import hotelling.stats as hts
import winsound
import sounddevice as sd


DATASET_DIRPATH = "C:/Users/t116545uhn/OneDrive - University of Toronto/data/sickkids_cm_dbs/patient_data"
# DATASET_DIRPATH = "C:/Users/lukaz/OneDrive - University of Toronto/data/sickkids_cm_dbs/patient_data"
ELEC_CODES = {"Central": "C",
              "Anterior": "A",
              "Posterior": "P",
              "Medial": "M",
              "Lateral": "L",
              "Anteriomedial": "AM",
              "Anteriolateral": "AL",
              "Posteriomedial": "PM",
              "Posteriolateral": "PL"}

class App(QApplication):

    def __init__(self):
        super().__init__()

        self.current_pt_dir = None
        self.file_meta = None
        self.current_i = None
        self.current_filename = None
        self.data = None

        self.window_main, self.grid_main = self.init_main_window()
        self.frame_plot, self.grid_plot = self.init_frame()
        self.grid_main.addWidget(self.frame_plot, 0, 0)
        self.grid_main.setRowStretch(1, 0)
        self.frame_control, self.grid_control = self.init_frame()
        self.grid_main.addWidget(self.frame_control, 1, 0)

        self.plots, self.layout_plot = self.init_plot()
        self.grid_plot.addWidget(self.layout_plot)
        self.vert_line = self.init_vertical_line_symbol()

        self.label_patient = QLabel("Patient:")
        self.grid_control.addWidget(self.label_patient, 0, 0)
        
        self.dropdown_patients = QComboBox()
        self.grid_control.addWidget(self.dropdown_patients, 0, 1)
        self.patient_dirs = self.init_dropdown()
        self.dropdown_patients.currentTextChanged.connect(self.dropdown_changed)
        
        self.label_data = QLabel("No data loaded")
        self.grid_control.addWidget(self.label_data, 0, 2, 1, 2)
        
        self.button_segment = QPushButton("Segment")
        self.grid_control.addWidget(self.button_segment, 0, 4)
        self.button_segment.clicked.connect(self.button_segment_clicked)
        self.button_segment.setCheckable(True)
        self.segment_item = None
        self.button_revert_seg = QPushButton("Revert Segment")
        self.grid_control.addWidget(self.button_revert_seg, 1, 4)
        self.button_revert_seg.clicked.connect(self.button_revert_seg_clicked)

        self.button_prev = QPushButton("Previous")
        self.grid_control.addWidget(self.button_prev, 1, 0, 1, 2)
        self.button_prev.clicked.connect(self.button_prev_clicked)
        self.button_next = QPushButton("Next")
        self.grid_control.addWidget(self.button_next, 1, 2, 1, 2)
        self.button_next.clicked.connect(self.button_next_clicked)

        self.label_a_noise = QLabel("alpha noise")
        self.grid_control.addWidget(self.label_a_noise, 2, 0)
        self.entry_a_noise = QLineEdit()
        self.grid_control.addWidget(self.entry_a_noise, 2, 1)

        self.label_a_lowlim = QLabel("alpha LL")
        self.grid_control.addWidget(self.label_a_lowlim, 3, 0)
        self.entry_a_lowlim = QLineEdit()
        self.grid_control.addWidget(self.entry_a_lowlim, 3, 1)

        self.label_a_gen = QLabel("alpha general")
        self.grid_control.addWidget(self.label_a_gen, 2, 2)
        self.entry_a_gen = QLineEdit()
        self.grid_control.addWidget(self.entry_a_gen, 2, 3)

        self.label_minvol = QLabel("Min. spk. vol.")
        self.grid_control.addWidget(self.label_minvol, 3, 2)
        self.entry_minvol = QLineEdit()
        self.grid_control.addWidget(self.entry_minvol, 3, 3)

        self.button_run = QPushButton("Run")
        self.grid_control.addWidget(self.button_run, 2, 4)
        self.button_run.clicked.connect(self.button_run_clicked)
        self.button_del = QPushButton("Delete")
        self.grid_control.addWidget(self.button_del, 3, 4)
        self.button_del.clicked.connect(self.button_del_clicked)

        self.label_status = QLabel("Ready")
        self.grid_control.addWidget(self.label_status, 4, 0, 1, 2, alignment=Qt.AlignmentFlag.AlignLeft)

        self.button_listen = QPushButton("Listen")
        self.grid_control.addWidget(self.button_listen, 4, 4)
        self.button_listen.clicked.connect(self.button_listen_clicked)

        self.exec()


    def init_main_window(self):
        window = QWidget()
        window.resize(1000, 600)
        window.setWindowTitle('Spike Checker')

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(0)

        window.setLayout(grid)
        window.show()
        return window, grid

    def init_frame(self):
        frame = QFrame()
        frame.setFrameShape(QFrame.Box)
        grid = QGridLayout()
        frame.setLayout(grid)
        return frame, grid
    
    def init_plot(self):
        plt_layout = pg.GraphicsLayoutWidget()
        plt1 = plt_layout.addPlot(row=0, col=0)
        plt0 = plt_layout.addPlot(row=1, col=0, rowspan=3)
        plt_layout.setBackground('white')
        plt_layout.ci.layout.setRowStretchFactor(1, 6)
        plt0.getAxis('bottom').setLabel('Time (s)')
        plt0.setClipToView(True)
        plt1.setClipToView(True)
        plt0.setDownsampling(True)
        plt1.setDownsampling(True)
        plt0.setXLink(plt1)
        plt1.getAxis('bottom').setTicks([])
        plt1.hideAxis('right')
        plt1.hideAxis('top')
        plt1.hideAxis('left')
        plt1.setMouseEnabled(x=True, y=False)
        return (plt0, plt1), plt_layout
    
    def init_dropdown(self):
        self.dropdown_patients.setPlaceholderText("Select")
        pt_dirs = os.listdir(DATASET_DIRPATH)
        pts = [d.split("_")[0] for d in pt_dirs]
        self.dropdown_patients.addItems(pts)
        return pt_dirs
    
    @Slot()
    def dropdown_changed(self):
        new_pt_dir = [d for d in self.patient_dirs if d.startswith(self.dropdown_patients.currentText())][0]
        self.current_pt_dir = new_pt_dir
        self.file_meta = pd.read_excel(f"{DATASET_DIRPATH}/{new_pt_dir}/ephys/mat/spikes/log.xlsx")
        self.current_i = 0
        self.load_disp_data()
    
    @staticmethod
    def init_vertical_line_symbol():
        symbol = QPainterPath()
        symbol.moveTo(0, -1)
        symbol.lineTo(0, 1)
        return symbol
    
    def load_disp_data(self):
        for p in self.plots:
            p.clear()
        
        row = self.file_meta.iloc[self.current_i]

        filename = row["Filename"].replace('mat', 'tnbs')
        self.label_data.setText(f"({self.current_i+1}/{self.file_meta.shape[0]}) {filename} | {row['Channel']}")
        
        if filename != self.current_filename:
            self.data = tnbs.load(f"{DATASET_DIRPATH}/{self.current_pt_dir}/ephys/tnbs/{filename}")
            self.current_file = filename
        ch = row["Channel"]
        if ch+"_SEGMENTED" in self.data.channel_names:
            ch += "_SEGMENTED"
        channel = self.data[ch]
        spike_indices = self.data.events.timestamps[np.char.decode(self.data.events.tags) == ELEC_CODES[row["Channel"].split("___")[-1]]].astype(int)

        t = np.arange(len(channel.signal))/channel.fs
        filtered = sp.signal.filtfilt(*sp.signal.iirfilter(4, 250, btype="highpass", fs=channel.fs), channel.signal)
        cont_item = pg.PlotDataItem(t, filtered, pen=pg.mkPen('k', width=1.5))
        spike_item = pg.ScatterPlotItem(t[spike_indices], filtered[spike_indices], size=5, pen=pg.mkPen("red"), brush=pg.mkBrush("red"))
        event_item = pg.ScatterPlotItem(x=t[spike_indices], y=[0]*len(spike_indices), symbol=self.vert_line, pen=pg.mkPen("red"), brush=pg.mkBrush("red"))
        self.plots[0].addItem(cont_item)
        self.plots[0].addItem(spike_item)
        self.plots[1].addItem(event_item)
        self.plots[0].getViewBox().setRange(xRange=(t[0], t[-1]))

        params = row["AlphaNoise": "MinSpikesVol"].values
        params[pd.isnull(params)] = ""
        params = params.astype(str)
        self.entry_a_noise.setText(params[0])
        self.entry_a_lowlim.setText(params[1])
        self.entry_a_gen.setText(params[2])
        self.entry_minvol.setText(params[3])
        
        self.button_segment_clicked(self.button_segment.isChecked())
    
    @Slot()
    def button_prev_clicked(self):
        if self.current_i == self.file_meta.index[0]:
            return
        self.current_i -= 1
        self.load_disp_data()
    
    @Slot()
    def button_next_clicked(self):
        if self.current_i == self.file_meta.index[-1]:
            return
        self.current_i += 1
        self.load_disp_data()
    
    def update_data_file(self):
        tnbs_filepath = f"{DATASET_DIRPATH}/{self.current_pt_dir}/ephys/tnbs/{self.file_meta.loc[self.current_i, 'Filename'].replace('mat', 'tnbs')}"
        if os.path.exists(tnbs_filepath):
            os.remove(tnbs_filepath)
        self.data.export(tnbs_filepath)
    
    def update_log_file(self):
        log_filepath = f"{DATASET_DIRPATH}/{self.current_pt_dir}/ephys/mat/spikes/log.xlsx"
        self.file_meta.to_excel(log_filepath, index=False)
    
    @Slot()
    def button_run_clicked(self):
        a_noise = float(self.entry_a_noise.text())
        a_ll = str(self.entry_a_lowlim.text())
        if a_ll == "":
            a_ll = None
        else:
            a_ll = float(a_ll)
        a_gen = float(self.entry_a_gen.text())
        mv = float(self.entry_minvol.text())

        self.label_status.setText("Running spike detection...")
        self.processEvents()
        self.run_spike_detection(mv, a_noise, a_ll, a_gen)
        self.update_data_file()
        self.update_log_file()
        self.load_disp_data()
        self.label_status.setText("Ready")
    
    @Slot()
    def button_del_clicked(self):
        self.data.remove_events(indices=np.where(np.char.decode(self.data.events.tags) == ELEC_CODES[self.file_meta.loc[self.current_i, "Channel"].split("___")[-1]])[0])
        self.file_meta.loc[self.current_i, "Detected"] = False    # Is it worth deleting the parameters too since they were not used to compute a null result?
        self.update_data_file()
        self.update_log_file()
        self.load_disp_data()

    @Slot()
    def button_segment_clicked(self, checked):
        if checked:
            x_range = self.plots[0].getViewBox().viewRange()[0]
            lb, ub = x_range[0] + (x_range[-1]-x_range[0])/4, x_range[0] + 3*(x_range[-1]-x_range[0])/4
            ch = self.file_meta.loc[self.current_i, "Channel"]
            self.segment_item = pg.LinearRegionItem(values=[lb, ub], bounds=[self.data[ch].t_start, self.data[ch].signal.size/self.data[ch].fs])
            self.plots[0].addItem(self.segment_item)
        else:
            self.plots[0].removeItem(self.segment_item)
    
    @Slot()
    def button_revert_seg_clicked(self):
        seg_ch_name = f"{self.file_meta.loc[self.current_i, 'Channel']}_SEGMENTED"
        if seg_ch_name in self.data.channel_names:
            self.data.remove_channel(seg_ch_name)
        self.button_del_clicked()
    
    @Slot()
    def button_listen_clicked(self):
        ch = self.file_meta.loc[self.current_i, "Channel"]
        if ch + "_SEGMENTED" in self.data.channel_names:
            ch += "_SEGMENTED"
        signal, fs = self.data[ch].signal.copy(), self.data[ch].fs
        filtered = sp.signal.filtfilt(*sp.signal.iirfilter(4, 250, btype="highpass", fs=fs), signal)
        audio = (filtered/max(np.abs(filtered))).astype(np.float32)
        # sd.default.device = [d["index"] for d in sd.query_devices() if "Speakers / Headphones" in d["name"]][0]
        sd.play(audio, samplerate=fs)
    
    def run_spike_detection(self, mv, a_noise, a_ll, a_gen):
        noise_alpha = a_noise
        noise_lower_lim_alpha = a_ll
        general_alpha = a_gen
        min_spike_volume = mv

        ch = self.file_meta.loc[self.current_i, "Channel"]
        code = ELEC_CODES[ch.split("___")[-1]]
        self.data.remove_events(indices=np.where(np.char.decode(self.data.events.tags) == code)[0])

        self.file_meta.loc[self.current_i, "Detected"] = False
        self.file_meta.loc[self.current_i, "AlphaNoise"] = noise_alpha
        self.file_meta.loc[self.current_i, "AlphaLowerLim"] = noise_lower_lim_alpha
        self.file_meta.loc[self.current_i, "AlphaGeneral"] = general_alpha
        self.file_meta.loc[self.current_i, "MinSpikesVol"] = min_spike_volume

        if ch + "_SEGMENTED" in self.data.channel_names:
            ch += "_SEGMENTED"
        channel = self.data[ch]
        signal, fs = channel.signal, channel.fs
        if self.button_segment.isChecked():
            seg_region = self.segment_item.getRegion()
            t = np.arange(len(signal))/fs
            signal = signal[(t >= seg_region[0]) & (t <= seg_region[1])]
            if "_SEGMENTED" not in ch:
                ch += "_SEGMENTED"
                self.data.add_channel(name=ch, signal=signal, fs=fs, units=channel.units, t_start=seg_region[0])
            else:
                channel.signal = signal
                channel.t_start = seg_region[0]
        
        recording_dur = len(signal)/fs

        min_n_spikes = min_spike_volume
        if recording_dur < 1:    # Adjust for shorter recording segments.
            min_n_spikes = np.ceil(recording_dur * min_spike_volume)

        if recording_dur > 60:
            print("Recorded signal too long")
            return
                    
        b, a = sp.signal.iirfilter(4, 250, btype="highpass", fs=fs)
        filtered = sp.signal.filtfilt(b, a, signal)
        dfiltered = np.abs(np.diff(filtered))

        spike_r = int(0.0005*fs)
        n_trials = len(signal)//10
        scores_noise = np.sum([dfiltered[i-spike_r: i+spike_r]*abs(filtered[i]) for i in np.random.randint(spike_r, len(signal)-spike_r, n_trials)], axis=1)

        threshold = np.percentile(filtered, 80)
        crosses = sp.signal.find_peaks(-filtered[spike_r: -spike_r], height=threshold, distance=spike_r)[0] + spike_r

        test_sums = np.sum([dfiltered[i-spike_r: i+spike_r]*abs(filtered[i]) for i in crosses], axis=1)
        if noise_lower_lim_alpha == None:
            crosses_sig = crosses[(test_sums > np.percentile(scores_noise, (1-noise_alpha)*100))]
        else:
            crosses_sig = crosses[(test_sums > np.percentile(scores_noise, (1-noise_alpha)*100)) & (test_sums < np.percentile(scores_noise, (1-noise_lower_lim_alpha)*100))]

        spikes = []
        for i in crosses_sig:
            window = np.copy(filtered[i-spike_r: i+spike_r])
            window -= np.mean(window)
            spikes.append(window)
        spikes = np.asarray(spikes)

        pca = sk.decomposition.PCA().fit(spikes)
        n_pcs = len(pca.components_)
        n_components = np.arange(n_pcs)[pca.explained_variance_ratio_ < 0.1][0] + 1
        if n_components == 1:
            n_components = 2
        spikes_pc = pca.transform(spikes)
        spikes_pc = spikes_pc[:, :n_components]

        if spikes_pc.shape[0] <= spikes_pc.shape[1]:
            # Cannot perform Gaussian KDE or continue the analysis on this data.
            print("Not enough data after PCA. No spikes detected.")
            return

        # n_tries = 20
        # fail = False
        # for i in range(n_tries):    # Super bootleg fix to the covariance error. Need to address problem itself (later).
        #     try:
        #         spikes_pc, labels, crosses_sig = self.recursive_Gaussian_cluster(spikes_pc, crosses_sig, general_alpha)
        #         break
        #     except:
        #         if i == n_tries-1:
        #             print(f"Process failed: ran out of tries on file {self.file_meta.loc[self.current_i, 'Filename']} -- {ch}")
        #             fail = True
        #         else:
        #             continue
        # if fail:
        #     self.file_meta[self.current_i, "Notes"] = "Failed"
        #     return
        spikes_pc, labels, crosses_sig = self.recursive_Gaussian_cluster(spikes_pc, crosses_sig, general_alpha)

        unique_labels = np.unique(labels)
        means = [np.mean(filtered[crosses_sig[labels==l]]) for l in unique_labels]
        noise_indices = np.empty(0, dtype=int)
        test_indices = np.empty(0, dtype=int)
        spikes_indices = np.empty(0, dtype=int)
        if len(unique_labels) > 1:
            print("\nNoise cluster characterized\n")
            noise_l = unique_labels[np.argmax(means)]
            noise_indices = np.append(noise_indices, crosses_sig[labels == noise_l])
            test_indices = np.append(test_indices, crosses_sig[labels != noise_l])
        else:
            return
            
        noise_sums = np.sum([dfiltered[i-spike_r: i+spike_r]*abs(filtered[i]) for i in noise_indices], axis=1)
        test_sums = np.sum([dfiltered[i-spike_r: i+spike_r]*abs(filtered[i]) for i in test_indices], axis=1)
        spikes_indices = test_indices[test_sums > np.percentile(noise_sums, (1-general_alpha)*100)]

        if len(spikes_indices) < min_n_spikes:
            return

        self.file_meta.loc[self.current_i, "Detected"] = True
        self.data.add_events(spikes_indices, [code]*len(spikes_indices))
        print("Done")
    
    @staticmethod
    def recursive_Gaussian_cluster(features, spike_idx, general_alpha):
    
        n_components = features.shape[1]
        spikes_pc = features
        crosses_sig = spike_idx
        
        print(f"{n_components} principal components; {spikes_pc.shape[0]} spikes")
        kde = sp.stats.gaussian_kde(spikes_pc.T)
        dim_size = np.ceil(spikes_pc.shape[0]**(1/n_components)).astype(int) * n_components
        cds = np.asarray([np.ravel(dim) for dim in np.meshgrid(*[np.linspace(min(spikes_pc[:,i]), max(spikes_pc[:,i]), dim_size) for i in range(n_components)])]).T
        idc = np.asarray([np.ravel(dim) for dim in np.meshgrid(*[np.arange(len(np.linspace(min(spikes_pc[:,i]), max(spikes_pc[:,i]), dim_size))) for i in range(n_components)])]).T
        grid = np.zeros([dim_size]*n_components)
        grid[*idc.T] = kde(cds.T)
        
        peak_grid = np.ones(grid.shape)
        for a in range(n_components):
            d_grid = np.zeros(grid.shape)
            d_grid[*sp.signal.argrelextrema(grid, np.greater, axis=a)] = 1    # argrelextrema is better single axis partial derivative
            peak_grid *= d_grid
        peaks_indices = np.asarray(np.where(peak_grid==1)).reshape((n_components, -1)).T
        peaks_order = np.argsort(grid[*peaks_indices.T])[::-1]    # Must be ordered so that later processing handles more significant clusters first.
        peaks_indices = peaks_indices[peaks_order]
        n_peaks = peaks_indices.shape[0]
        min_peaks, max_peaks = 2, 10
        if n_peaks > max_peaks:
            n_peaks = max_peaks
            peaks_indices = peaks_indices[:n_peaks]
        elif n_peaks <= 1:
            print("Stopped. Insufficient number of peaks (n <= 1)")
            if n_peaks == 0:
                peaks_indices = np.append(peaks_indices, np.reshape(idc[grid[*idc.T].argmax()], (1, -1)), axis=0)
                n_peaks += 1
            peaks_indices = np.append(peaks_indices, np.asarray([np.random.randint(0, max(idc[:,i]), size=min_peaks-n_peaks) for i in range(n_components)]).T, axis=0)
            n_peaks = min_peaks
        print(n_peaks, "initial peak(s)/clusters")
        
        # Approximate means
        approx_means = cds[[np.where(np.all(idc==peak, axis=1)==True)[0] for peak in peaks_indices]].reshape((-1, n_components))
        
        # Approximate precision matrices
        # Cannot compute cov matrix with sample size <= n_components, need to reduce potentially inflated num init clusters.
        while n_peaks >= 2:    # Proceed until optimal/maximum number of init clusters is reached based on kmeans estimate.
            kmeans = sk.cluster.KMeans(n_clusters=n_peaks, init=approx_means)
            init_clus_estimates = kmeans.fit_predict(spikes_pc)
            clus, counts = np.unique_counts(init_clus_estimates)
            to_rm = clus[counts <= n_components]
            if len(to_rm) == 0:
                break
            n_peaks -= len(to_rm)
            approx_means = np.delete(approx_means, to_rm, axis=0)
        print(n_peaks, "peaks after adjustment")
        if n_peaks <= 1:    # No viable clusters
            return [], [], []
        
        def is_pos_def(mat):
            return np.all(np.linalg.eig(mat)[0] > 0)
        
        def is_symmetrical(mat):
            return np.all(mat==mat.T)
        
        def fix_cov_lpd(c):
            # Shin et al., 2005
            lam1 = min(np.linalg.eig(c)[0]).real
            e = 1e-6
            I = np.identity(c.shape[0])
            c += (e - lam1)*I
            return c
        
        approx_covs = []
        approx_precisions = []
        for p in range(n_peaks):
            
            init_clus = spikes_pc[init_clus_estimates==p].T
            cov = np.cov(init_clus)
            
            # Check positive definite
            if not is_pos_def(cov) or np.linalg.det(cov) == 0:
                cov = fix_cov_lpd(cov)
                # cov, a = sk.covariance.ledoit_wolf(init_clus.T)
                print("Fixed covariance matrix")
            
            prec = np.linalg.inv(cov)
            
            # Check symmetrical
            if not is_symmetrical(prec):
                prec = (prec + prec.T) / 2
            
            approx_covs.append(cov)
            approx_precisions.append(prec)
        
        if len(approx_means) == 0:
            approx_means = None
            approx_precisions = None
        
        # Recursive Gaussian mixture modeling
        
        converged = False
        while not converged:
            mix = sk.mixture.GaussianMixture(n_components=n_peaks,
                                            means_init=approx_means,
                                            precisions_init=approx_precisions)
            mix.fit(spikes_pc)
            labels = mix.predict(spikes_pc)
            
            # Reduce if there are redundant labels (no spikes)
            n_labels = len(np.unique(labels))
            if n_labels != n_peaks:
                missing = list(filter(lambda n: n not in np.unique(labels), np.arange(n_peaks)))
                approx_means = np.delete(approx_means, missing, axis=0)
                approx_precisions = np.delete(approx_precisions, missing, axis=0)
                n_peaks = n_labels
                print("Empty labels detected. Reducing...")
                print(f"New: n clusters = {n_peaks}")
                print()
                continue
            
            # Reduce if there are insignificant labels (< 3 spikes)
            label_counts = np.asarray([len(labels[labels==l]) for l in range(n_peaks)])
            invalid_labels = np.where(label_counts < 3)[0]
            if len(invalid_labels) > 0:
                invalid_spikes = []
                for invalid in invalid_labels:
                    invalid_spikes += list(np.where(labels == invalid)[0])        
                spikes_pc = np.delete(spikes_pc, invalid_spikes, axis=0)
                crosses_sig = np.delete(crosses_sig, invalid_spikes, axis=0)
                n_peaks -= len(invalid_labels)
                approx_means = np.delete(approx_means, invalid_labels, axis=0)
                approx_precisions = np.delete(approx_precisions, invalid_labels, axis=0)
                print("Insignificant label(s) detected. Reducing...")
                print(f"REDUCTION: {len(invalid_labels)} label(s) and {len(invalid_spikes)} spikes removed.")
                print(f"New: n clusters = {n_peaks}")
                print()
                continue
            
            # Reduce/merge distributions if not statistically different
            means = mix.means_
            samples, ground = mix.sample(1000)
            to_merge = []
            for p0 in range(n_peaks):
                for p1 in range(n_peaks):
                    if p1 == p0:
                        continue
                    p0_points = spikes_pc[labels==p0] - means[p0]
                    p1_points = spikes_pc[labels==p1] - means[p0]
                    
                    t2, F, pvalue, Sigma_pool = hts.hotelling_t2(p0_points, p1_points, bessel=True)
                    # https://github.com/dionresearch/hotelling/tree/master
                    
                    if pvalue >= general_alpha:
                        to_merge.append((p0, p1))
            to_merge = np.asarray(to_merge)
            if len(to_merge) > 0:
                print("Overlapping distributions found. Reducing...")
                print(f"REDUCTION: merged clusters {to_merge}")
                for p in range(n_peaks):
                    merge_with_ = to_merge[np.any(to_merge == p, axis=1)]
                    merge_with = np.unique(merge_with_[merge_with_ != p])
                    if len(merge_with) == 0:
                        continue    # Merges still required, but specific p is not involved.
                    # Will only complete merges on an ordered basis. Refitting may either present more merging oppourtunities or fix itself. Already sorted according to density.
                    n_peaks -= len(merge_with)
                    approx_means[p] = np.concat([samples[ground==m] for m in merge_with], axis=0).mean()
                    
                    to_keep = np.all(np.isin(to_merge, np.append(merge_with, p), invert=True), axis=1)
                    to_merge = to_merge[to_keep]
                    if len(to_merge) == 0:
                        approx_means = approx_means[:n_peaks, :]
                        approx_precisions = approx_precisions[:n_peaks]
                        print(f"New: n clusters = {n_peaks}")
                        print()
                        break
                    
                continue
            
            converged = True
        
        return spikes_pc, labels, crosses_sig

App()



