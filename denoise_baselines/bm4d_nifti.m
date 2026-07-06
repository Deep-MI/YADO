% wrapper scripts to batch-run Rician BM4D denoising from here: https://webpages.tuni.fi/foi/RiceOptVST/

function bm4d_nifty(inPath, outPath)
% bm4d_nifty Read a NIfTI volume, denoise with BM4D (Rician, unknown noise), and save as NIfTI.
% Usage (from shell via MATLAB -batch):
%   matlab -batch "bm4d_nifty('in.nii.gz','out.nii.gz')"
%
% Inputs:
%   inPath  - path to input NIfTI (.nii or .nii.gz)
%   outPath - path to output NIfTI (.nii or .nii.gz)
%
% Notes:
% - Uses bm4d(z, 'Rice') to denoise assuming Rician noise with unknown sigma.
% - Preserves NIfTI metadata (dimensions, transform, datatype where possible).
% - Supports compressed output if outPath ends with .nii.gz (requires MATLAB with niftiwrite 'Compressed' support).
%
% Edge cases handled:
% - Validates input existence and NIfTI readability.
% - If output directory does not exist, attempts to create it.
% - Falls back to writing .nii and gzipping if MATLAB version lacks 'Compressed' option.

    narginchk(2,2);

    % Validate input path
    if ~isfile(inPath)
        error('Input file does not exist: %s', inPath);
    end

    % Ensure output directory exists
    [outDir, outName, outExt] = fileparts(outPath);
    if isempty(outDir)
        outDir = '.';
    end
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end

    % Read NIfTI info and data
    try
        info = niftiinfo(inPath);
    catch ME
        error('Failed to read NIfTI header from %s: %s', inPath, ME.message);
    end
    try
        z = niftiread(info);
    catch ME
        error('Failed to read NIfTI data from %s: %s', inPath, ME.message);
    end

    % Convert to double for BM4D processing
    z = double(z);

    % Run BM4D with Rician noise assumption (unknown sigma)
    den = bm4d(z, 'Rice');

    % Convert back to original class if appropriate
    origData = niftiread(info); % just to determine original class reliably
    origClass = class(origData);
    switch origClass
        case {'uint8','int8','uint16','int16','uint32','int32'}
            % Clip and cast to original integer type
            dmin = double(intmin(origClass));
            dmax = double(intmax(origClass));
            den = max(min(den, dmax), dmin);
            den = cast(round(den), origClass);
        case {'single'}
            den = single(den);
        otherwise
            % Keep as double
    end

    % Prepare output filename and compression
    wantsGz = endsWith(outPath, '.nii.gz', 'IgnoreCase', true);
    wantsNii = endsWith(outPath, '.nii', 'IgnoreCase', true);

    % Base name without compression extension for niftiwrite when using 'Compressed'
    if wantsGz
        baseOut = fullfile(outDir, outName); % outName is 'out.nii' part without .gz
        % If outName doesn't end with .nii (e.g., user gave foo.gz without .nii), add .nii
        if ~endsWith(outName, '.nii', 'IgnoreCase', true)
            baseOut = fullfile(outDir, [outName, '.nii']);
        end
    else
        % Non-gz path as given
        baseOut = fullfile(outDir, [outName, outExt]);
    end

    % Write NIfTI, trying 'Compressed' if supported
    wrote = false;
    try
        if wantsGz
            niftiwrite(den, baseOut, info, 'Compressed', true);
        else
            niftiwrite(den, baseOut, info);
        end
        wrote = true;
    catch ME
        % Fallback for older MATLAB without 'Compressed' support
        if wantsGz
            try
                tmpBase = fullfile(outDir, outName);
                if ~endsWith(tmpBase, '.nii', 'IgnoreCase', true)
                    tmpBase = [tmpBase, '.nii'];
                end
                niftiwrite(den, tmpBase, info);
                % gzip the .nii into .nii.gz
                gzip(tmpBase);
                movefile([tmpBase, '.gz'], outPath, 'f');
                % Remove the uncompressed temp file
                delete(tmpBase);
                wrote = true;
            catch ME2
                error('Failed to write compressed NIfTI: %s | Fallback error: %s', ME.message, ME2.message);
            end
        else
            rethrow(ME);
        end
    end

    if ~wrote
        error('Unknown error occurred while writing output to %s', outPath);
    end

    if wantsGz
        fprintf('BM4D denoising complete. Output written to: %s\n', outPath);
    else
        fprintf('BM4D denoising complete. Output written to: %s\n', baseOut);
    end
end
